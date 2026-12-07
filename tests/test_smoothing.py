import math

import numpy as np
import pytest

from ddd.config import SmoothingConfig
from ddd.smoothing import NOT_SURE, Smoother, ema_alpha

CFG = SmoothingConfig(tau=0.6, min_hold=0.5, unsure_below=0.40)
DT = 1 / 30


def onehot(i, p=0.91):
    v = np.full(10, (1 - p) / 9)
    v[i] = p
    return v


def feed(sm, start, seconds, probs, dt=DT):
    out, n = [], round(seconds / dt)
    for k in range(n):
        out.append(sm.update(start + k * dt, probs))
    return out, start + n * dt


def test_alpha_formula():
    assert ema_alpha(0.1, 0.6) == pytest.approx(1 - math.exp(-0.1 / 0.6))
    assert ema_alpha(0, 0.6) == 0
    assert ema_alpha(0.1, 0) == 1


def test_ema_maths_and_irregular_dt():
    sm = Smoother(CFG)
    a, b = onehot(0), onehot(3)
    sm.update(0.0, a)
    r = sm.update(0.25, b)
    alpha = 1 - math.exp(-0.25 / 0.6)
    np.testing.assert_allclose(r.probs, a + alpha * (b - a))
    assert r.probs.sum() == pytest.approx(1)
    # two half steps equal one full step (time-based, frame-rate independent)
    s1, s2 = Smoother(CFG), Smoother(CFG)
    s1.update(0, a); s2.update(0, a)
    s1.update(0.2, b)
    s2.update(0.1, b); s2.update(0.2, b)
    np.testing.assert_allclose(s1.probs, s2.probs)


def test_first_frame_not_sure_until_hold_then_one_event():
    sm = Smoother(CFG)
    rs, _ = feed(sm, 0, 1.0, onehot(2))
    shown = [r.shown for r in rs]
    events = [r.event for r in rs if r.event]
    first = next(k for k, s in enumerate(shown) if s == 2)
    assert all(s == NOT_SURE for s in shown[:first])
    assert first * DT == pytest.approx(0.5, abs=DT)
    assert len(events) == 1 and events[0]["class"] == 2
    assert events[0]["conf"] == pytest.approx(rs[first].probs[2])
    assert rs[first].since_t == pytest.approx(events[0]["t"])


def test_hold_blocks_short_flicker():
    sm = Smoother(CFG)
    _, t = feed(sm, 0, 2.0, onehot(0))
    rs, t = feed(sm, t, 0.3, onehot(5, 0.99))     # brief: class 5 may become top, but not for 0.5 s
    rs2, t = feed(sm, t, 2.0, onehot(0))
    assert all(r.shown == 0 for r in rs + rs2)
    assert not any(r.event for r in rs + rs2)


def test_change_after_hold_emits_one_event_and_since():
    sm = Smoother(CFG)
    _, t = feed(sm, 0, 2.0, onehot(0))
    rs, _ = feed(sm, t, 3.0, onehot(6))
    ev = [r for r in rs if r.event]
    assert len(ev) == 1 and ev[0].event["class"] == 6
    k_top = next(k for k, r in enumerate(rs) if r.top == 6)
    k_ev = next(k for k, r in enumerate(rs) if r.event)
    assert (k_ev - k_top) * DT == pytest.approx(0.5, abs=DT)
    assert rs[-1].shown == 6 and rs[-1].since_t == ev[0].event["t"]
    assert rs[-1].shown_conf == pytest.approx(rs[-1].probs[6])


def test_not_sure_state_and_back():
    sm = Smoother(CFG)
    _, t = feed(sm, 0, 2.0, onehot(1))
    flat = np.full(10, 0.1)
    rs, t = feed(sm, t, 3.0, flat)
    ev = [r.event for r in rs if r.event]
    assert ev and ev[0]["class"] == NOT_SURE and len(ev) == 1
    assert rs[-1].shown == NOT_SURE
    assert rs[-1].shown_conf == pytest.approx(rs[-1].probs.max())
    rs, _ = feed(sm, t, 3.0, onehot(4))
    ev = [r.event for r in rs if r.event]
    assert len(ev) == 1 and ev[0]["class"] == 4


def test_hold_resets_when_candidate_changes():
    sm = Smoother(SmoothingConfig(tau=1e-6, min_hold=0.5, unsure_below=0.4))  # tau ~0: smoothed == raw
    _, t = feed(sm, 0, 1.0, onehot(0))
    # alternate 7 and 8 every 0.3 s: neither holds 0.5 s, display stays on 0
    for k in range(6):
        rs, t = feed(sm, t, 0.3, onehot(7 if k % 2 == 0 else 8))
        assert all(r.shown == 0 for r in rs)
