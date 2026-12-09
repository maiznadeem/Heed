import math

import numpy as np
import pytest

from ddd.config import SmoothingConfig
from ddd.smoothing import NOT_SURE, Smoother, alert_state, distracted_share, ema_alpha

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


# alert mode: attentive, phone, eat_drink, groom, away, yawn, no_driver
TONES7 = ["ok", "phone", "warn", "warn", "warn", "warn", "idle"]


@pytest.mark.parametrize("probs, want", [
    ([0.05, 0.10, 0.05, 0, 0, 0, 0.80], 6),          # idle largest and >= 0.5
    ([0.20, 0.30, 0, 0, 0, 0, 0.50], 6),             # idle exactly 0.5 and largest
    ([0.01, 0.10, 0.50, 0.30, 0, 0.04, 0.05], 2),    # p_dis share 0.94/0.95 = 0.989: top distracted class
    ([0.96, 0.01, 0.01, 0, 0, 0, 0.02], 0),          # p_ok share 0.96/0.98 >= 0.95
    ([0.40, 0.55, 0, 0, 0, 0, 0.05], -1),            # neither share reaches 0.95
    ([0.03, 0.47, 0.03, 0, 0, 0, 0.47], -1),         # idle 0.47 < 0.5, dis share 0.5/0.53 < 0.95
    ([0.001, 0.30, 0.20, 0, 0, 0, 0.499], 1),        # idle under 0.5: dis share 0.998 wins, top is phone
    ([0, 0, 0, 0, 0, 0, 0.4], -1),                   # p_dis + p_ok = 0 and idle < 0.5
])
def test_alert_state_branches(probs, want):
    assert alert_state(np.array(probs), TONES7, 0.95) == want


def test_alert_state_threshold_edge_and_no_idle_class():
    assert alert_state(np.array([0.05, 0.95, 0, 0, 0, 0, 0]), TONES7, 0.95) == 1   # share exactly at the threshold
    assert alert_state(np.array([0.06, 0.94, 0, 0, 0, 0, 0]), TONES7, 0.95) == NOT_SURE
    tones10 = ["ok"] + ["phone"] * 4 + ["warn"] * 5                                 # State Farm: no idle class
    assert alert_state(onehot(0, 0.991), tones10, 0.95) == 0 and alert_state(onehot(3, 0.991), tones10, 0.95) == 3
    assert alert_state(onehot(3, 0.5), tones10, 0.95) == NOT_SURE   # 0.5 + 8 * 0.0556 distracted vs 0.0556 ok: 0.94
    assert distracted_share(np.array([0.06, 0.94, 0, 0, 0, 0, 0]), TONES7) == pytest.approx(0.94)
    assert distracted_share(np.array([0, 0, 0, 0, 0, 0, 1.0]), TONES7) is None


def test_alert_mode_smoother_holds_and_reports_share():
    sm = Smoother(CFG, TONES7, 0.95)
    sure = np.array([0.01, 0.98, 0.01, 0, 0, 0, 0])
    rs, t = feed(sm, 0, 1.0, sure)
    assert rs[-1].shown == 1 and rs[-1].p_distracted == pytest.approx(0.99)
    assert next(k for k, r in enumerate(rs) if r.shown == 1) * DT == pytest.approx(0.5, abs=DT)
    # top-1 is still phone, but the share drops under 0.95: Not sure once it has held 0.5 s, never a flicker
    rs, t = feed(sm, t, 3.0, np.array([0.30, 0.70, 0, 0, 0, 0, 0]))
    assert all(r.top == 1 for r in rs) and rs[-1].shown == NOT_SURE
    assert len([r for r in rs if r.event]) == 1
    # today's rule would show phone here (0.70 >= unsure_below)
    plain, _ = feed(Smoother(CFG), 0, 2.0, np.array([0.30, 0.70, 0, 0, 0, 0, 0]))
    assert plain[-1].shown == 1 and plain[-1].p_distracted is None


SHARP = SmoothingConfig(tau=1e-6, min_hold=0.5, unsure_below=0.4)   # tau ~0: smoothed == raw
PHONE, AWAY = np.array([0.01, 0.60, 0, 0, 0.39, 0, 0]), np.array([0.01, 0.39, 0, 0, 0.60, 0, 0])


def test_alert_mode_holds_the_group_so_trading_distractions_still_show():
    sm = Smoother(SHARP, TONES7, 0.95)
    _, t = feed(sm, 0, 1.0, np.array([0.98, 0.01, 0, 0, 0, 0, 0.01]))
    assert sm.shown == 0
    rs = []
    for k in range(12):                     # phone and away trade places every 0.2 s: shorter than the 0.5 s hold
        out, t = feed(sm, t, 0.2, PHONE if k % 2 == 0 else AWAY)
        rs += out
    first = next(k for k, r in enumerate(rs) if r.shown != 0)
    assert first * DT == pytest.approx(0.5, abs=DT)                   # distracted after one hold
    assert all(r.shown in (1, 4) for r in rs[first:])                  # and stays distracted
    assert all(r.shown == (1 if r.probs[1] > r.probs[4] else 4) for r in rs[first:])   # the most probable, at once
    assert all(r.event["class"] in (1, 4) for r in rs[first:] if r.event) and sum(bool(r.event) for r in rs) > 2
    assert all(r.shown_conf == pytest.approx(0.99 / 1.0) for r in rs[first:])          # the distracted share
    # the same feed without alert mode: each class keeps restarting the hold, the shown state never moves
    sm = Smoother(SHARP)
    _, t = feed(sm, 0, 1.0, np.array([0.98, 0.01, 0, 0, 0, 0, 0.01]))
    for k in range(12):
        out, t = feed(sm, t, 0.2, PHONE if k % 2 == 0 else AWAY)
        assert all(r.shown == 0 and not r.event for r in out)


def test_alert_mode_confidence_is_the_share_that_set_the_state():
    sm = Smoother(SHARP, TONES7, 0.95)
    rs, t = feed(sm, 0, 1.0, np.array([0.80, 0.02, 0.01, 0, 0, 0, 0.17]))
    assert rs[-1].shown == 0 and rs[-1].shown_conf == pytest.approx(0.80 / 0.83)          # 1 - distracted share
    assert rs[-1].event is None and next(r for r in rs if r.event).event["conf"] == pytest.approx(0.80 / 0.83)
    rs, t = feed(sm, t, 1.0, np.array([0.01, 0.50, 0.40, 0, 0, 0, 0.09]))
    assert rs[-1].shown == 1 and rs[-1].shown_conf == pytest.approx(0.90 / 0.91)          # distracted share
    np.testing.assert_allclose(rs[-1].probs, [0.01, 0.50, 0.40, 0, 0, 0, 0.09])         # class list unchanged
    rs, _ = feed(sm, t, 1.0, np.array([0.01, 0.01, 0, 0, 0, 0, 0.98]))
    assert rs[-1].shown == 6 and rs[-1].shown_conf == pytest.approx(0.98)                # idle: its probability


def test_event_carries_the_shown_class_probability_for_the_page():
    """The page prints one number per class everywhere: the class's own probability, not the share."""
    sm = Smoother(SHARP, TONES7, 0.95)
    rs, t = feed(sm, 0, 1.0, np.array([0.80, 0.02, 0.01, 0, 0, 0, 0.17]))
    assert next(r for r in rs if r.event).event["p"] == pytest.approx(0.80)
    rs, t = feed(sm, t, 1.0, np.array([0.01, 0.50, 0.40, 0, 0, 0, 0.09]))
    ev = next(r for r in rs if r.event).event
    assert ev["class"] == 1 and ev["p"] == pytest.approx(rs[-1].probs[1]) and ev["conf"] == pytest.approx(0.90 / 0.91)
    sm = Smoother(SHARP)                                 # plain mode: watching reports the top probability
    rs, _ = feed(sm, 0, 1.0, np.array([0.3, 0.3, 0.2, 0.1, 0.1, 0, 0]))
    assert all(r.event is None or r.event["p"] == pytest.approx(r.probs.max()) for r in rs if r.shown == -1)


def test_name_hold_delays_a_name_change_inside_the_distracted_group():
    """With name_hold, another distraction must lead for that long before the shown name changes; the alert stays."""
    phone, eat = np.array([0.01, 0.60, 0.30, 0, 0, 0, 0.09]), np.array([0.01, 0.30, 0.60, 0, 0, 0, 0.09])
    sm = Smoother(SmoothingConfig(tau=1e-6, min_hold=0.5, unsure_below=0.4, name_hold=1.0), TONES7, 0.8)
    rs, t = feed(sm, 0, 1.0, phone)
    assert rs[-1].shown == 1
    rs, t = feed(sm, t, 0.6, eat)                        # leads for under a second: the name stays
    assert all(r.shown == 1 for r in rs)
    rs, t = feed(sm, t, 0.2, phone)                      # the lead is broken, so the clock starts again
    rs, t = feed(sm, t, 0.8, eat)
    assert all(r.shown == 1 for r in rs)
    rs, t = feed(sm, t, 0.5, eat)
    assert rs[-1].shown == 2 and sum(r.event is not None for r in rs) == 1
    sm0 = Smoother(SmoothingConfig(tau=1e-6, min_hold=0.5, unsure_below=0.4), TONES7, 0.8)   # default: at once
    rs, t = feed(sm0, 0, 1.0, phone)
    rs, t = feed(sm0, t, 0.3, eat)
    assert rs[-1].shown == 2

