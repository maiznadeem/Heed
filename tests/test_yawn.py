import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pytest

from ddd.config import SmoothingConfig
from ddd.fuse import FACE_FILES, FakeStudent, FakeTokenSource, FuseRunner, StripBuffer, fuse_config, runner_for
from ddd.smoothing import NOT_SURE
from ddd.yawn import OFF, GridSampler, JawTimer, YawnCue, driver_jaw, frame_index, hold_samples
from test_fuse import ATT, DIS, TONES7, runner
from test_record import FakeModel, FakeSource

BLOCK = {"student": ["k0.onnx", "k1.onnx"], "tau": 0.97}
YAWN = 5                                                  # "yawn" in the seven classes


def fuse_record(tmp_path, fuse_runner, frames=40):
    """test_fuse's processor scenario -> (frames.jsonl bytes with the wall-clock fps zeroed, session.json's fuse block, states)."""
    from ddd.core import Processor
    from ddd.record import Recorder
    model, cfg = FakeModel(alert_threshold=0.8, fuse=BLOCK), SmoothingConfig()
    rec = Recorder(tmp_path, FakeSource(), model, cfg, mode="batch")
    p = Processor(model, cfg, rec, fuse=fuse_runner)
    states = [p.step(np.full((4, 4, 3), k % 7, np.uint8), k / 10, k) for k in range(frames)]
    p.close()
    folder = rec.close()
    body = re.sub(rb'"fps":[0-9.e+-]+', b'"fps":0', (folder / "frames.jsonl").read_bytes())
    return body, json.loads((folder / "session.json").read_text(encoding="utf-8"))["fuse"], states


# the same scenario run on origin/main 7e454c2 (before the yawn cue): sha256 of frames.jsonl with the fps values zeroed
GOLDEN_OFF = "f5edf2e9fd1c32cc1a06fffa5eb6514b350c602472c8e355f3d673370f00cd78"


def test_off_by_default_records_byte_identical(tmp_path):
    body, block, states = fuse_record(tmp_path, runner(lambda x, ok: ATT))
    assert hashlib.sha256(body).hexdigest() == GOLDEN_OFF
    assert block == {**BLOCK, "combine": "mean", "face": FACE_FILES} and "yawn" not in block
    assert all("yawn" not in s["fuse"] for s in states)


# ------------------------------------------------------------------------------------------------------------------ timer
def cue(jaw_at, fps=10.0, **kw):
    """A YawnCue whose jawOpen is jaw_at(grid time ms); frames carry nothing."""
    return YawnCue(lambda frame, t_ms: jaw_at(t_ms), fps=fps, name=YAWN, **kw)


def alerts(c, frames):
    """frames: frame indices fed at t = n / fps -> {n: state}."""
    return {n: c.step(None, n / c.grid.fps) for n in frames}


@pytest.mark.parametrize("n_open,fires", [(9, False), (10, True), (25, True)])
def test_timer_exactly_ten_samples(n_open, fires):
    c = cue(lambda t: 0.8 if 1000 <= t < 1000 + 100 * n_open else 0.1)
    S = alerts(c, range(60))
    on = [n for n, s in S.items() if s["alert"]]
    assert on == (list(range(19, 10 + n_open)) if fires else [])         # the 10th open sample (1.9 s) is the first alert
    assert S[10 + n_open - 1]["run_s"] == round(n_open / 10, 1) and S[10 + n_open]["run_s"] == 0.0


def test_timer_missing_sample_breaks_the_run():
    c = cue(lambda t: 0.8)
    S = alerts(c, [n for n in range(40) if n != 14])                     # no frame for grid time 1.4 s
    assert [n for n, s in S.items() if s["alert"]] == [9, 10, 11, 12, 13] + list(range(24, 40))
    assert S[15]["run_s"] == 0.1                                         # a fresh run after the gap
    c = cue(lambda t: None if t == 1400 else 0.8)                        # no face at 1.4 s: the same
    assert [n for n, s in alerts(c, range(40)).items() if not s["alert"]] == list(range(9)) + list(range(14, 24))


def test_timer_threshold_at_four_decimals():
    t = JawTimer(0.5, 1)
    assert [t.update(g, j)[1] for g, j in enumerate([0.5, 0.50004, 0.50006, 0.5001, None, 0.9])] == \
        [False, False, True, True, False, True]                           # round(jaw, 4) > 0.5: the CSV value the rule read
    assert hold_samples(1.0) == 10 and hold_samples(1.4) == 14
    for bad in (0, 0.05, 1.05, -1):
        with pytest.raises(ValueError):
            hold_samples(bad)


def test_state_is_the_last_grid_sample_at_or_before_t():
    c = cue(lambda t: 0.8, fps=30.0)
    S = alerts(c, range(60))
    for n, s in S.items():
        g = int(n / 30 * 10 + 1e-6)                                      # the grid time <= t
        assert s["alert"] == (g >= 9) and s["run_s"] == round((g + 1) / 10, 1) and s["jaw_open"] == 0.8
    assert cue(lambda t: 0.8, fps=30.0).step(None, -0.01) == OFF


# -------------------------------------------------------------------------------------------------------------- sampling
def sampled(sampler, times, payloads=None):
    out = []
    for k, t in enumerate(times):
        out += sampler.push(t, k if payloads is None else payloads[k])
    return out


@pytest.mark.parametrize("fps", [15.0, 30.0, 29.97, 25.0, 7.5])
def test_grid_sampling_takes_the_extractors_frame(fps):
    n_frames = int(20 * fps)
    S = sampled(GridSampler(fps), [n / fps for n in range(n_frames)])
    gs = [g for g, _ in S]
    assert gs == list(range(len(gs))) and frame_index(gs[-1] * 100, fps) < n_frames <= frame_index((gs[-1] + 1) * 100, fps)
    for g, n in S:
        assert n == int(round(g * 100 / 1000.0 * fps))                   # extract_signals.frame_index, Python round
        assert abs(n / fps - g / 10) <= 0.5 / fps + 1e-9                 # ... the nearest frame (a tie at 15 fps: the even one)
    if fps == 15.0:
        assert dict(S)[1] == 2 and dict(S)[3] == 4 and dict(S)[5] == 8   # 1.5 -> 2, 4.5 -> 4, 7.5 -> 8 (half to even)


def test_grid_sampling_skipped_frames_and_start():
    S = dict(sampled(GridSampler(30.0), [n / 30 for n in range(60) if n not in (10, 11, 12, 13, 14)]))
    assert sorted(set(range(20)) - set(S)) == [4]                        # grid 0.4 s is frame 12: skipped, no sample
    S = sampled(GridSampler(30.0, start_ms=1000), [n / 30 for n in range(60)])
    assert [g for g, _ in S] == list(range(10, 20))


def test_grid_sampling_camera_is_nearest_by_time():
    rng = np.random.default_rng(1)
    times = np.cumsum(rng.uniform(0.01, 0.13, 400))                      # 8 .. 100 fps, jittered
    times = times[(times < 10) | (times > 10.6)].tolist()                # a gap
    mine = sampled(GridSampler(None), times, times)
    buf, ref = StripBuffer(step=0.1, tiles=1), []
    for t in times:
        ref += [(round(s.t / 0.1), s.items[0]) for s in buf.push(t, t)]
    assert mine == ref and len(mine) > 200
    for g, t in mine:
        near = [x for x in times if abs(x - g / 10) <= 0.05 + 1e-9]
        assert t == min(near, key=lambda x: abs(x - g / 10))


# --------------------------------------------------------------------------------------------------------------- the OR
def yawn_runner(student_fn, jaw_at, fps=20.0):
    return FuseRunner(FakeTokenSource(), FakeStudent(student_fn), TONES7, 0.97, yawn=cue(jaw_at, fps=fps))


def play(r, seconds, shown_at=lambda t: NOT_SURE, fps=20):
    return {round(k / fps, 5): r.step(np.full((2, 2, 3), k / fps, np.float32), k / fps, {"shown": shown_at(k / fps)})
            for k in range(round(seconds * fps))}


def test_or_and_names():
    jaw = lambda t: 0.8 if 1000 <= t < 2500 or 4000 <= t < 5500 or 7000 <= t < 8500 else 0.1
    stu = lambda x, ok: DIS if 6.5 <= float(x[4, 0]) < 9 else ATT                       # the student alerts on moments 6.5-8.75
    app = lambda t: 4 if 4.0 <= t < 6.0 else 0                                            # the app shows "away" 4-6 s
    out = play(yawn_runner(stu, jaw), 10.0, app)
    assert all(set(o) == {"alert", "source", "name", "s", "t_moment", "moments", "yawn"} for o in out.values())
    assert all(set(o["yawn"]) == {"jaw_open", "run_s", "alert"} for o in out.values())
    cue_on = [t for t, o in out.items() if o["yawn"]["alert"]]
    assert cue_on == [round(k / 20, 5) for k in range(38, 50)] + [round(k / 20, 5) for k in range(98, 110)] + \
        [round(k / 20, 5) for k in range(158, 170)]                                       # 1.9-2.45 s, 4.9-5.45 s, 7.9-8.45 s
    for t, o in out.items():
        assert o["alert"] == (o["source"] is not None)
        if 4.0 <= t < 6.0:                                       # the app alerts: its class, whatever the cue does
            assert o["source"] == "app" and o["name"] == 4
        elif o["t_moment"] is not None and 6.5 <= o["t_moment"] < 9:   # the student alerts: its argmax
            assert o["source"] == "student" and o["name"] == 2
        elif o["yawn"]["alert"]:                                 # the cue alone: the app's "yawn" class
            assert o["source"] == "yawn" and o["name"] == YAWN
        else:
            assert not o["alert"] and o["name"] == -1
    assert out[2.0]["source"] == "yawn" and out[5.0]["source"] == "app" and out[8.0]["source"] == "student"
    assert [m for o in out.values() for m in o["moments"]] == \
        [m for o in play(runner(stu), 10.0, app).values() for m in o["moments"]]          # per-grid moments: unchanged


def test_processor_record_with_yawn(tmp_path):
    body, block, states = fuse_record(tmp_path, yawn_runner(lambda x, ok: ATT, lambda t: 0.9, fps=10.0))
    rows = [json.loads(l) for l in body.decode("utf-8").splitlines()]
    assert [r["fuse"]["yawn"] for r in rows] == [s["fuse"]["yawn"] for s in states]
    assert [r["fuse"]["yawn"]["alert"] for r in rows] == [k >= 9 for k in range(40)]


def test_photo_never_runs_the_cue():
    """A still has no time axis: photo() never calls the cue; its state is OFF on every call, and it never alerts alone."""
    calls = []
    r = FuseRunner(FakeTokenSource(), FakeStudent(lambda x, ok: ATT), TONES7, 0.97,
                   yawn=YawnCue(lambda frame, t_ms: calls.append(t_ms) or 0.9, fps=10.0, name=YAWN))
    frame = np.zeros((2, 2, 3), np.float32)
    out = [r.photo(frame, {"shown": NOT_SURE}) for _ in range(17)]
    assert calls == [] and all(o["yawn"] == OFF and not o["alert"] and o["name"] == -1 for o in out)
    assert [len(o["moments"]) for o in out] == [1] + [0] * 16
    assert r.photo(frame, {"shown": 4})["source"] == "app"


# --------------------------------------------------------------------------------------------------------------- config
def test_fuse_config_yawn_entry():
    c = fuse_config({"fuse": {**BLOCK, "yawn": {"jaw_open": 0.5, "hold_s": 1.0}}})
    assert c == {**BLOCK, "combine": "mean", "face": FACE_FILES, "yawn": {"jaw_open": 0.5, "hold_s": 1.0}}
    assert fuse_config({"fuse": {**BLOCK, "yawn": {}}})["yawn"] == {"jaw_open": 0.5, "hold_s": 1.0}
    assert fuse_config({"fuse": {**BLOCK, "yawn": {"hold_s": 1.4}}})["yawn"] == {"jaw_open": 0.5, "hold_s": 1.4}
    for bad in (True, None, [], {"jaw": 0.5}, {"jaw_open": 1.0}, {"jaw_open": "0.5"}, {"hold_s": 0.25}, {"hold_s": 0},
                {"jaw_open": True}):
        with pytest.raises(ValueError):
            fuse_config({"fuse": {**BLOCK, "yawn": bad}})


def test_runner_for_yawn_needs_a_yawn_class():
    six = ["attentive", "phone", "eat_drink", "groom", "away", "no_driver"]
    m = FakeModel(alert_threshold=0.8, classes=six, labels=six, fuse={**BLOCK, "yawn": {}})
    m.json_path = "models/x.json"
    with pytest.raises(ValueError, match="yawn"):
        runner_for(m, SmoothingConfig(), fps=30.0)


# ----------------------------------------------------------------------------------------------------------- landmarker
class _P:
    def __init__(self, x, y):
        self.x, self.y = x, y


class _C:
    def __init__(self, n, s):
        self.category_name, self.score = n, s


class _R:
    def __init__(self, lm, bl):
        self.face_landmarks, self.face_blendshapes = lm, bl


def box(x0, y0, x1, y1):
    return [_P(x0, y0), _P(x1, y1), _P((x0 + x1) / 2, (y0 + y1) / 2)]


def test_driver_jaw_is_the_largest_face():
    small, big = box(0.1, 0.1, 0.2, 0.2), box(0.4, 0.4, 0.7, 0.8)
    bl = lambda j: [_C("jawOpen", j), _C("mouthClose", 0.1)]
    assert driver_jaw(_R([small, big], [bl(0.1), bl(0.7)]), 640, 480) == pytest.approx(0.7)
    assert driver_jaw(_R([big, small], [bl(0.7), bl(0.1)]), 640, 480) == pytest.approx(0.7)
    assert driver_jaw(_R([big, box(0.4, 0.4, 0.7, 0.8)], [bl(0.3), bl(0.9)]), 640, 480) == pytest.approx(0.3)   # tie: the first
    assert driver_jaw(_R([], []), 640, 480) is None
    assert driver_jaw(_R([big], [[_C("mouthClose", 0.1)]]), 640, 480) is None


LANDMARKER = Path(os.environ.get("HEED_LANDMARKER", "C:/Work/Claude/workspace/distracted-driver/scratch/heed-face/mpmodel/"
                                                    "face_landmarker.task"))


@pytest.mark.skipif(not LANDMARKER.is_file(), reason="face_landmarker.task not on this machine (HEED_LANDMARKER)")
def test_mediapipe_landmarker_on_synthetic_frames():
    pytest.importorskip("mediapipe")
    from ddd.yawn import MPJaw
    log = []
    c = YawnCue(MPJaw(LANDMARKER), fps=30.0, name=YAWN, log=log)
    rng = np.random.default_rng(0)
    try:
        for n in range(45):                                            # 1.5 s of noise and flat frames: no face
            frame = rng.integers(0, 255, (240, 320, 3), np.uint8) if n % 2 else np.full((240, 320, 3), 128, np.uint8)
            assert c.step(frame, n / 30) == {"jaw_open": None, "run_s": 0.0, "alert": False}
    finally:
        c.close()
    assert [x[0] for x in log] == list(range(0, 1500, 100)) and all(x[1] is None for x in log)
