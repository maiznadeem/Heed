import threading

import numpy as np
import pytest

from ddd.config import CropConfig, SmoothingConfig
from ddd.fuse import D, FACE_FILES, MID, TILES, FakeStudent, FakeTokenSource, app_alert
from ddd.fusev import (KNOBS, VERIFIER_SIZE, AsyncVerifier, FakeVerifier, FuseV, FuseVRunner, fusev_config, student_idle,
                       verifier_view)
from ddd.smoothing import NOT_SURE

TONES7 = ["ok", "phone", "warn", "warn", "warn", "warn", "idle"]
ATT = [0.90, 0.02, 0.02, 0.02, 0.02, 0.01, 0.01]       # s = 0.09
DIS = [0.10, 0.10, 0.60, 0.05, 0.05, 0.05, 0.05]       # s = 0.85/0.95, argmax among 1..5 = eat_drink (2)
IDLE = [0.10, 0.20, 0.05, 0.0, 0.0, 0.0, 0.65]         # s = 0.71 but no driver dominates


def test_verifier_view_size():
    v = verifier_view(np.full((720, 1280, 3), 100, np.uint8), CropConfig())
    assert v.shape == (VERIFIER_SIZE[1], VERIFIER_SIZE[0], 3)


# ----------------------------------------------------------------------------------------------------------------- fuse
class StubV:
    """A synchronous stand-in for AsyncVerifier: answers land when the test says so."""
    def __init__(self, busy=False):
        self.busy, self.sent, self.results = busy, [], {}

    def submit(self, key, frames):
        if self.busy:
            return False
        self.sent.append(key)
        self.busy = True
        return True

    def land(self, p):
        self.results[self.sent[-1]] = p
        self.busy = False

    result = lambda self, k: self.results.get(k)
    pending = lambda self, k: self.busy and self.sent and self.sent[-1] == k
    forget = lambda self, k: self.results.pop(k, None)
    close = lambda self: None


FR = [np.zeros(1)] * 5


def run(fv, seq, t0=0.0):
    """seq: list of probs, one per 0.25 s moment -> outputs (app off)."""
    out = []
    for k, p in enumerate(seq):
        fv.moment(t0 + 0.25 * k, p, FR)
        out.append(fv.output(False, NOT_SURE))
    return out


def test_trigger_only_when_s_high_and_not_idle():
    v = StubV()
    fv = FuseV(v)
    run(fv, [ATT] * 8 + [IDLE] * 8)
    assert v.sent == [] and fv.checks == 0
    assert student_idle(np.array(IDLE)) and not student_idle(np.array(DIS))
    run(fv, [DIS], t0=4.0)
    assert v.sent == [1]


def test_truth_table():
    # app alert alone: shown, source app, the app's class; the student is not asked
    v = StubV(); fv = FuseV(v); fv.moment(0, ATT, FR)
    o = fv.output(True, 1)
    assert o["fusev_alert"] and o["source"] == "app" and o["name"] == 1 and v.sent == []
    # student without a verifier answer (pending): no alert
    v = StubV(); fv = FuseV(v)
    o = run(fv, [DIS] * 8)[-1]
    assert not o["fusev_alert"] and o["pending"] and o["p_yes"] is None and o["s"] == pytest.approx(0.85 / 0.95, abs=1e-4)
    # verifier says yes: alert, named by the student's argmax among the distraction heads
    v.land(0.8)
    o = run(fv, [DIS], t0=2.0)[-1]
    assert o["fusev_alert"] and o["source"] == "student+verifier" and o["name"] == 2 and o["p_yes"] == 0.8 and not o["pending"]
    # the app's alert wins the source and the name
    assert fv.output(True, 4)["source"] == "app" and fv.output(True, 4)["name"] == 4
    # verifier says no: no alert
    v = StubV(); fv = FuseV(v); run(fv, [DIS] * 2); v.land(0.3)
    assert not any(o["fusev_alert"] for o in run(fv, [DIS] * 8, t0=0.5))
    # nothing hot, no app: nothing
    v = StubV(); fv = FuseV(v)
    assert run(fv, [ATT])[-1] == {"fusev_alert": False, "source": None, "name": -1, "s": pytest.approx(0.09 / 0.99, abs=1e-4),
                                  "p_yes": None, "pending": False, "t_moment": 0.0}


def test_min_hold_on_and_off():
    v = StubV(); fv = FuseV(v, min_hold=0.5)
    fv.moment(0.0, DIS, FR); v.land(0.9)                # the answer lands at once: the hot run has lasted 0 s
    assert not fv.output(False, -1)["fusev_alert"]
    fv.moment(0.25, DIS, FR); assert not fv.output(False, -1)["fusev_alert"]
    fv.moment(0.5, DIS, FR); assert fv.output(False, -1)["fusev_alert"]          # hot for 0.5 s with a yes: on
    fv.moment(0.75, ATT, FR); assert fv.output(False, -1)["fusev_alert"]         # a 0.25 s dip does not drop it
    fv.moment(1.0, DIS, FR); assert fv.output(False, -1)["fusev_alert"]
    fv.moment(1.25, ATT, FR); fv.moment(1.5, ATT, FR)
    assert fv.output(False, -1)["fusev_alert"]
    fv.moment(1.75, ATT, FR); assert not fv.output(False, -1)["fusev_alert"]     # off after 0.5 s without
    # an answer that lands after a long hot run shows at once
    v = StubV(); fv = FuseV(v); run(fv, [DIS] * 8); v.land(0.9)
    assert run(fv, [DIS], t0=2.0)[-1]["fusev_alert"]


def test_debounce_recheck_and_episode_cache():
    v = StubV(); fv = FuseV(v, recheck_s=4.0, episode_gap_s=1.0)
    run(fv, [DIS] * 4)                                     # 0 .. 0.75 s: one check in flight, no second submit
    assert v.sent == [1]
    v.land(0.9)
    run(fv, [DIS] * 11, t0=1.0)                            # 1.0 .. 3.5 s: cached, no re-check before 4 s
    assert v.sent == [1]
    run(fv, [DIS] * 2, t0=4.0)                             # 4.0 s: the re-check of the same episode
    assert v.sent == [1, 1] and fv.p_yes() == 0.9          # the cached answer stays while it runs
    v.land(0.2)
    assert run(fv, [DIS], t0=4.5)[-1]["p_yes"] == 0.2
    run(fv, [ATT] * 3, t0=4.75)                            # 0.75 s cold: the same episode
    run(fv, [DIS], t0=5.5)
    assert fv.episode == 1 and v.sent == [1, 1]
    run(fv, [ATT] * 5, t0=5.75)                            # >= 1 s cold: the episode ends, its answer goes
    assert fv.episode is None and fv.p_yes() is None and 1 not in v.results
    run(fv, [DIS], t0=7.0)
    assert fv.episode == 2 and v.sent == [1, 1, 2]


def test_busy_verifier_retries_next_moment():
    v = StubV(busy=True); fv = FuseV(v)
    run(fv, [DIS] * 2)
    assert v.sent == [] and fv.last_check is None
    v.busy = False
    run(fv, [DIS], t0=0.5)
    assert v.sent == [1]


def test_missing_verifier_tile_no_check():
    v = StubV(); fv = FuseV(v)
    fv.moment(0, DIS, [None] + FR[1:])
    assert v.sent == []


# ------------------------------------------------------------------------------------------------------- async verifier
def test_async_verifier_one_in_flight_and_results_by_key():
    gate = threading.Event()
    clock = iter(range(100)).__next__
    fake = FakeVerifier(p_yes=0.7, gate=gate)
    av = AsyncVerifier(fake, clock=clock)
    try:
        assert av.submit("e1", FR)
        assert not av.submit("e2", FR) and av.pending("e1") and not av.pending("e2")
        assert av.result("e1") is None
        gate.set()
        assert av.wait_idle()
        assert av.result("e1") == 0.7 and fake.calls == 1 and len(av.latencies) == 1
        fake.p_yes = lambda frames: 0.1
        assert av.submit("e1", FR) and av.wait_idle() and av.result("e1") == 0.1   # a re-check replaces the answer
        fake.p_yes = lambda frames: 1 / 0                                          # a failed check keeps the last answer
        assert av.submit("e1", FR) and av.wait_idle() and av.result("e1") == 0.1
        av.forget("e1")
        assert av.result("e1") is None
    finally:
        av.close()
    assert not av.thread.is_alive()


def test_inline_verifier():
    av = AsyncVerifier(FakeVerifier(0.6), background=False)
    assert av.thread is None and av.submit(1, FR) and av.result(1) == 0.6 and not av.pending(1)


# ---------------------------------------------------------------------------------------------------------------- runner
def make_runner(student_fn, p_yes=0.9):
    return FuseVRunner(FakeTokenSource(), FakeStudent(student_fn), AsyncVerifier(FakeVerifier(p_yes), background=False),
                       TONES7, CropConfig(), view=lambda f, crop: f)


def test_runner_end_to_end_with_fakes():
    seen = []

    def student(x, ok):
        seen.append((x.shape, ok.copy(), x[ok][:, 0].copy()))
        return DIS if x[MID, 0] >= 100 else ATT        # the moment's own tile decides
    r = make_runner(student)
    state = {"shown": NOT_SURE}
    outs = []
    for k in range(30 * 6):                            # 6 s at 30 fps; the frame is bright from 2 s on
        t = k / 30
        outs.append((t, r.step(np.full((4, 4, 3), 200 if t >= 2.0 else 10, np.uint8), t, state)))
    assert all(sh == (TILES, D) for sh, _, _ in seen)
    first = next(t for t, o in outs if o["fusev_alert"])
    assert first == pytest.approx(3.5, abs=1 / 30 + 1e-9)       # moment 2.0 hot -> hold 0.5 s -> moment 2.5 seen at 3.5 s
    o = outs[-1][1]
    assert o["source"] == "student+verifier" and o["name"] == 2 and o["p_yes"] == 0.9 and o["t_moment"] == pytest.approx(4.75)
    assert r.fv.checks == 1                            # one episode, under recheck_s long


def test_app_alert():
    assert app_alert({"shown": 1}, TONES7) and app_alert({"shown": 4}, TONES7)
    assert not app_alert({"shown": 0}, TONES7) and not app_alert({"shown": 6}, TONES7) and not app_alert({"shown": NOT_SURE}, TONES7)


# ---------------------------------------------------------------------------------------------------------------- config
def test_fusev_config():
    assert fusev_config({}) is None
    c = fusev_config({"fusev": {"student": "s.onnx", "verifier": "v", "v_min": 0.6}})
    assert c == {"student": "s.onnx", "verifier": "v", **KNOBS, "v_min": 0.6, "face": FACE_FILES}
    for bad in ({"student": "s.onnx"}, {"student": "s", "verifier": "v", "s_low": 1.0}, {"student": "s", "verifier": "v", "x": 1}, "s"):
        with pytest.raises(ValueError):
            fusev_config({"fusev": bad})


# --------------------------------------------------------------------------------------------------------- processor
def test_processor_with_fusev(tmp_path):
    from test_record import FakeModel, FakeSource
    from ddd.core import Processor
    from ddd.record import Recorder
    model, cfg = FakeModel(alert_threshold=0.8), SmoothingConfig()
    runner = make_runner(lambda x, ok: DIS, p_yes=0.2)            # the verifier says no: the app alone decides
    p = Processor(model, cfg, Recorder(tmp_path, FakeSource(), model, cfg, mode="batch"), fuse=runner)
    states = [p.step(np.zeros((4, 4, 3), np.uint8), k / 10, k) for k in range(40)]
    p.close()
    assert all(set(s["fusev"]) == {"fusev_alert", "source", "name", "s", "p_yes", "pending", "t_moment"} for s in states)
    on = [s for s in states if s["shown"] == 1]
    assert on and all(s["fusev"]["source"] == "app" and s["fusev"]["name"] == 1 for s in on)
    assert all(not s["fusev"]["fusev_alert"] for s in states if s["shown"] == NOT_SURE)
    assert states[-1]["fusev"]["p_yes"] == 0.2
