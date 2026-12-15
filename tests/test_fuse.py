import hashlib
import json
import math

import numpy as np
import pytest

from ddd.config import CropConfig, SmoothingConfig
from ddd.fuse import (D, FACE_FILES, MID, TILES, AppTokenSource, FakeStudent, FakeTokenSource, FuseRunner, MeanStudent,
                      OnnxAway, OnnxStudent, StripBuffer, fuse_config, runner_for, share, sigmoid)
from ddd.smoothing import NOT_SURE

TONES7 = ["ok", "phone", "warn", "warn", "warn", "warn", "idle"]
ATT = [0.90, 0.02, 0.02, 0.02, 0.02, 0.01, 0.01]       # s = 0.0909
DIS = [0.01, 0.10, 0.80, 0.03, 0.02, 0.02, 0.02]       # s = 0.97 / 0.98 = 0.9898, student argmax among 1..5 = eat_drink (2)
IDLE = [0.005, 0.30, 0.0, 0.0, 0.0, 0.0, 0.695]        # no driver dominates, s = 0.30 / 0.305 = 0.984


# ------------------------------------------------------------------------------------------------------------ strip grid
def strips_of(times, **kw):
    buf, out = StripBuffer(**kw), []
    for t in times:
        out += [(t, s) for s in buf.push(t, t)]    # the "frame" is its own time
    return out


def test_strip_grid_30fps_one_second_lookahead():
    times = [k / 30 for k in range(121)]          # 0 .. 4 s
    out = strips_of(times)
    moments = [s.t for _, s in out]
    assert moments == pytest.approx([0.0 + 0.25 * k for k in range(len(moments))])
    assert moments[0] == 0 and moments[-1] == pytest.approx(3.0)
    for t, s in out:
        assert t >= s.t + 1.0 - 1e-9 and t == s.t_ready      # emitted only once the frame at t + 1 s exists
        assert t < s.t + 1.0 + 1 / 30 + 1e-9                  # ... and at once then
        for k, f in enumerate(s.items):                       # each tile is the nearest frame to its grid time
            g = s.t + (k - MID) * 0.25
            if g < 0:
                assert f is None
            else:
                assert abs(f - g) <= 1 / 60 + 1e-9
    assert out[0][1].ok.tolist() == [False] * 4 + [True] * 5


def test_strip_missing_tiles_and_irregular_fps():
    rng = np.random.default_rng(0)
    times = np.cumsum(rng.uniform(0.02, 0.2, 60))             # 5 .. 50 fps, jittered
    times = times[(times < 2.4) | (times > 3.1)]              # a 0.7 s gap: grid times 2.5, 2.75, 3.0 have no frame within 0.125 s
    out = strips_of(times.tolist())
    k0 = round(out[0][1].t / 0.25)
    assert [s.t for _, s in out] == pytest.approx([0.25 * k for k in range(k0, k0 + len(out))])
    for _, s in out:
        for k, f in enumerate(s.items):
            g = s.t + (k - MID) * 0.25
            near = times[np.abs(times - g) <= 0.125 + 1e-9]
            if len(near) and g >= 0:
                assert f == near[np.argmin(np.abs(near - g))]          # the nearest frame, never a farther one
            else:
                assert f is None
    s3 = next(s for _, s in out if s.t == pytest.approx(2.75))
    assert s3.ok.tolist()[3:6] == [False, False, False]


def test_strip_buffer_bounded_and_preps_each_tile_once():
    calls = []
    buf = StripBuffer(prep=lambda f: calls.append(f) or f)
    for k in range(30 * 60):                  # one minute at 30 fps
        buf.push(k / 30, k)
    assert len(buf.done) <= 12 and len(buf.open) <= 2
    assert len(calls) == len(set(calls)) == 240                 # 4 Hz, whatever the fps
    assert buf.push(10.0, 0) == []                              # time going back: ignored


# ----------------------------------------------------------------------------------------------------------------- rule
def test_share_and_mean_student():
    assert share(np.array(DIS)) == pytest.approx(0.97 / 0.98)
    assert share(np.array([0, 0, 0, 0, 0, 0, 1.0])) == 0.0
    a, b = FakeStudent(lambda x, ok: ATT), FakeStudent(lambda x, ok: DIS)
    x, ok = np.zeros((TILES, D), np.float32), np.ones(TILES, bool)
    np.testing.assert_allclose(MeanStudent([a, b])(x, ok), (np.array(ATT) + np.array(DIS)) / 2)
    np.testing.assert_allclose(MeanStudent([b])(x, ok), DIS)                 # one model = that model alone


def runner(student_fn, tau=0.97, w_of=None, tokens=None):
    return FuseRunner(tokens or FakeTokenSource(), FakeStudent(student_fn), TONES7, tau, w_of=w_of)


def play(r, seconds, probs_at, shown_at=lambda t: NOT_SURE, fps=20):
    """Frames whose pixels carry their time; the student reads the middle tile's time; the app shows shown_at(t)."""
    out = []
    for k in range(round(seconds * fps)):
        t = k / fps
        out.append((t, r.step(np.full((2, 2, 3), t, np.float32), t, {"shown": shown_at(t)})))
    return out


def by_moment(out):
    return {m["t"]: m for _, o in out for m in o["moments"]}


def test_fuse_rule_per_moment_no_hold_no_idle_gate():
    seq = {2.0: DIS, 2.25: ATT, 3.0: IDLE}                     # one hot moment, then a no-driver moment with s >= tau
    out = play(runner(lambda x, ok: seq.get(round(float(x[MID, 0]) * 4) / 4, ATT)), 5.0, None)
    M = by_moment(out)
    assert sorted(M) == pytest.approx([0.25 * k for k in range(len(M))])   # every grid moment decided exactly once
    assert M[2.0] == {"t": 2.0, "s": round(0.97 / 0.98, 5), "tiles": 9, "student_alert": True, "app_alert": False, "alert": True,
                      "name": 2}                                          # a single moment alerts: no hold
    assert not M[2.25]["alert"] and M[2.25]["name"] == -1                   # and drops at once
    assert M[3.0]["alert"] and M[3.0]["name"] == 1                          # no idle gate: no_driver is in p, not in s
    assert sum(m["alert"] for m in M.values()) == 2
    t_seen, o = next((t, o) for t, o in out if o["moments"] and o["moments"][0]["t"] == 2.0)
    assert t_seen == pytest.approx(3.0) and o["alert"] and o["source"] == "student" and o["name"] == 2 and o["t_moment"] == 2.0


def test_fuse_tau_is_inclusive_and_strict():
    p_at = lambda s: [1 - s, s, 0, 0, 0, 0, 0]
    for s, want in ((0.97, True), (0.9699, False)):
        M = by_moment(play(runner(lambda x, ok, s=s: p_at(s)), 2.0, None))
        assert all(m["student_alert"] is want for m in M.values())


def test_fuse_app_alert_and_names():
    shown = lambda t: 4 if 1.0 <= t < 2.0 else 0                          # the app shows "away" from 1 s to 2 s, else attentive
    out = play(runner(lambda x, ok: DIS if float(x[MID, 0]) >= 1.5 else ATT), 4.0, None, shown)
    M = by_moment(out)
    assert M[1.0] == {**M[1.0], "app_alert": True, "student_alert": False, "alert": True, "name": 4}   # app alone: the app's class
    assert M[1.5]["app_alert"] and M[1.5]["student_alert"] and M[1.5]["name"] == 4                   # both: the app names it
    assert M[2.5]["app_alert"] is False and M[2.5]["student_alert"] and M[2.5]["name"] == 2          # student alone: its argmax
    assert not M[0.5]["alert"] and M[0.5]["name"] == -1
    now = dict(out)
    o = now[1.25]                                      # live: the app's current state wins the source and the name
    assert o["alert"] and o["source"] == "app" and o["name"] == 4
    o = now[3.5]                                       # the app is back to attentive; the latest moment (2.5) is the student's
    assert o["source"] == "student" and o["name"] == 2 and o["t_moment"] == 2.5


def test_fuse_mid_tile_missing_app_unknown():
    r = runner(lambda x, ok: DIS)
    times = [k / 20 for k in range(80) if not 1.85 <= k / 20 <= 2.15]     # no frame within 0.125 s of 2.0
    M = {}
    for t in times:
        for m in r.step(np.zeros((2, 2, 3), np.float32), t, {"shown": 1})["moments"]:
            M[m["t"]] = m
    assert M[2.0]["app_alert"] is None and M[2.0]["tiles"] == 8 and M[2.0]["alert"] and M[2.0]["name"] == 2
    assert M[1.0]["app_alert"] is True and M[1.0]["name"] == 1


def test_fuse_tokens_get_the_apps_w():
    seen = []
    w_now = {"w": None}
    tok = lambda f, w=None: seen.append(w) or np.zeros(D, np.float32)
    r = runner(lambda x, ok: ATT, w_of=lambda: w_now["w"], tokens=tok)
    for k in range(30):
        w_now["w"] = k
        r.step(np.zeros((2, 2, 3), np.float32), k / 10, {"shown": 0})
    assert seen and seen == sorted(set(seen)) and all(w % 5 in (0, 2, 3) for w in seen)   # each tile's own frame's W


def test_app_token_source_layout():
    class Face:
        def __call__(self, view):
            self.shape = view.shape
            return np.arange(1605, dtype=np.float32)
    f = Face()
    tok = AppTokenSource(CropConfig(), f)
    t = tok(np.zeros((480, 960, 3), np.uint8), w=np.ones(3584, np.float32))
    assert t.shape == (D,) and t[:3584].sum() == 3584 and t[3584] == 0 and f.shape == (480, 640, 3)   # the 4:3 view
    with pytest.raises(ValueError):
        tok(np.zeros((480, 640, 3), np.uint8))           # no W and no w_fn
    assert tok(None) is None


# ---------------------------------------------------------------------------------------------------------------- config
def test_fuse_config():
    assert fuse_config({}) is None
    c = fuse_config({"fuse": {"student": ["k0.onnx", "k1.onnx"], "tau": 0.97, "combine": "mean"}})
    assert c == {"student": ["k0.onnx", "k1.onnx"], "tau": 0.97, "combine": "mean", "face": FACE_FILES}
    assert fuse_config({"fuse": {"student": "k0.onnx", "tau": 0.95, "face": {"yunet": "y.onnx"}}}) == {
        "student": ["k0.onnx"], "tau": 0.95, "combine": "mean", "face": {**FACE_FILES, "yunet": "y.onnx"}}
    for bad in ({"student": "k0.onnx"}, {"student": [], "tau": 0.97}, {"student": "k0.onnx", "tau": 1.0},
                {"student": "k0.onnx", "tau": 0.97, "combine": "max"}, {"student": "k0.onnx", "tau": 0.97, "idle": True},
                {"student": "k0.onnx", "tau": 0.97, "face": {"x": 1}}, "k0.onnx"):
        with pytest.raises(ValueError):
            fuse_config({"fuse": bad})


def test_runner_for_needs_alert_mode_and_one_block():
    from test_record import FakeModel
    assert runner_for(FakeModel(alert_threshold=0.8), SmoothingConfig()) is None
    with pytest.raises(ValueError):
        runner_for(FakeModel(fuse={"student": "k.onnx", "tau": 0.97}), SmoothingConfig())
    with pytest.raises(ValueError):
        runner_for(FakeModel(alert_threshold=0.8, fuse={"student": "k.onnx", "tau": 0.97},
                             fusev={"student": "s", "verifier": "v"}), SmoothingConfig())


def test_with_outputs(tmp_path):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper
    from ddd.model import with_outputs
    g = helper.make_graph([helper.make_node("Relu", ["x"], ["mid"]), helper.make_node("Neg", ["mid"], ["y"])], "g",
                          [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])])
    p = tmp_path / "m.onnx"
    onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=10), p)
    import onnxruntime as ort
    s = ort.InferenceSession(with_outputs(p, ["mid"]), providers=["CPUExecutionProvider"])
    y, mid = s.run(["y", "mid"], {"x": np.array([[-1.0, 2.0]], np.float32)})
    assert mid.tolist() == [[0.0, 2.0]] and y.tolist() == [[-0.0, -2.0]]
    assert with_outputs(p, ["y"]) == str(p)                     # already an output: the file itself


# --------------------------------------------------------------------------------------------------- processor and record
def test_processor_without_fuse_unchanged(tmp_path):
    from test_record import FakeModel, FakeSource
    from ddd.core import Processor
    from ddd.record import Recorder
    cfg = SmoothingConfig()
    rows = {}
    for name, extra in (("plain", {}), ("alert", {"alert_threshold": 0.8})):
        model = FakeModel(**extra)
        a = Processor(model, cfg, Recorder(tmp_path / name / "a", FakeSource(), model, cfg, mode="batch"))
        b = Processor(model, cfg, Recorder(tmp_path / name / "b", FakeSource(), model, cfg, mode="batch"), fuse=None)
        sa = [a.step(None, k / 10, k) for k in range(12)]
        sb = [b.step(None, k / 10, k) for k in range(12)]
        strip = lambda ss: [{k: v for k, v in s.items() if k != "fps"} for s in ss]
        assert strip(sa) == strip(sb) and all("fuse" not in s and "fusev" not in s for s in sa)
        a.close(); b.close()
        session = json.loads((a.recorder.close() / "session.json").read_text(encoding="utf-8"))
        assert "fuse" not in session and "fusev" not in session
        rows[name] = sa
    assert set(rows["alert"][0]) - set(rows["plain"][0]) == {"p_distracted"}


def test_processor_with_fuse(tmp_path):
    from test_record import FakeModel, FakeSource
    from ddd.core import Processor
    from ddd.record import Recorder
    block = {"student": ["k0.onnx", "k1.onnx"], "tau": 0.97}
    model, cfg = FakeModel(alert_threshold=0.8, fuse=block), SmoothingConfig()
    rec = Recorder(tmp_path, FakeSource(), model, cfg, mode="batch")
    p = Processor(model, cfg, rec, fuse=runner(lambda x, ok: ATT))
    states = [p.step(np.zeros((4, 4, 3), np.uint8), k / 10, k) for k in range(40)]
    p.close()
    rows = [json.loads(l) for l in (rec.close() / "frames.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows == states and all(set(s["fuse"]) == {"alert", "source", "name", "s", "t_moment", "moments"} for s in states)
    on = [s for s in states if s["shown"] == 1]
    assert on and all(s["fuse"]["source"] == "app" and s["fuse"]["name"] == 1 for s in on)
    assert sum(len(s["fuse"]["moments"]) for s in states) == 12            # moments 0 .. 2.75 s are decided by 3.9 s
    session = json.loads((rec.dir / "session.json").read_text(encoding="utf-8"))
    assert session["fuse"] == {**block, "combine": "mean", "face": FACE_FILES}


def test_docs_example_model_json_parses():
    from pathlib import Path
    from ddd.model import alert_threshold, class_info
    meta = json.loads((Path(__file__).resolve().parent.parent / "docs" / "fuse-model.example.json").read_text(encoding="utf-8"))
    c = fuse_config(meta)
    assert c["student"] == [f"fuse_student_k{k}_s{s}.onnx" for k in (0, 1) for s in range(5)] and c["tau"] == 0.92
    assert c["face"]["facex"] == "driver_clip.onnx"
    assert c["away"] == {"heads": ["fuse_away_k0.onnx", "fuse_away_k1.onnx"], "tau": 0.93, "combine": "mean"}
    assert alert_threshold(meta) == 0.8 and class_info(meta)["tones"] == TONES7


# ------------------------------------------------------------------------------------------------- FUSE2: the away channel
AWAY_BLOCK = {"heads": ["a0.onnx", "a1.onnx"], "tau": 0.94, "combine": "mean"}


def test_fuse_config_away_block():
    base = {"student": ["k0.onnx", "k1.onnx"], "tau": 0.97}
    assert "away" not in fuse_config({"fuse": base})                       # no block: FUSE's parsed block exactly
    c = fuse_config({"fuse": {**base, "away": AWAY_BLOCK}})
    assert c == {"student": ["k0.onnx", "k1.onnx"], "tau": 0.97, "combine": "mean", "face": FACE_FILES, "away": AWAY_BLOCK}
    assert fuse_config({"fuse": {**base, "away": {"heads": ["a.onnx"], "tau": 0.5}}})["away"] == {
        "heads": ["a.onnx"], "tau": 0.5, "combine": "mean"}
    for bad in ({"heads": ["a.onnx"]}, {"heads": [], "tau": 0.94}, {"heads": "a.onnx", "tau": 0.94},
                {"heads": ["a.onnx", ""], "tau": 0.94}, {"heads": ["a.onnx"], "tau": 1.0}, {"heads": ["a.onnx"], "tau": 0},
                {"heads": ["a.onnx"], "tau": True}, {"heads": ["a.onnx"], "tau": "0.9"},
                {"heads": ["a.onnx"], "tau": 0.94, "combine": "max"}, {"heads": ["a.onnx"], "tau": 0.94, "hold": 1},
                ["a.onnx"], None):
        with pytest.raises(ValueError):
            fuse_config({"fuse": {**base, "away": bad}})


def away_runner(student_fn, away_fn, tau=0.97, away_tau=0.94, away_name=4):
    return FuseRunner(FakeTokenSource(), FakeStudent(student_fn), TONES7, tau, away=lambda x, ok: away_fn(x, ok),
                      away_tau=away_tau, away_name=away_name)


def test_fuse2_or_rule_truth_table_and_names():
    """The moment at t = 2 s, every combination of the three channels: alert = app OR student OR away; the name is the app's
    class, else the student's argmax, else the away class."""
    for app_on in (False, True):
        for stu_on in (False, True):
            for aw_on in (False, True):
                r = away_runner(lambda x, ok: DIS if stu_on else ATT, lambda x, ok: 0.95 if aw_on else 0.5)
                M = by_moment(play(r, 4.0, None, lambda t: 1 if app_on else 0))
                m = M[2.0]
                assert (m["app_alert"], m["student_alert"], m["away_alert"]) == (app_on, stu_on, aw_on)
                assert m["alert"] is (app_on or stu_on or aw_on)
                assert m["name"] == (1 if app_on else 2 if stu_on else 4 if aw_on else -1)
                assert m["q"] == (0.95 if aw_on else 0.5) and set(m) == {"t", "s", "q", "tiles", "student_alert", "away_alert",
                                                                         "app_alert", "alert", "name"}


def test_fuse2_away_only_alert_live_and_inclusive_tau():
    r = away_runner(lambda x, ok: ATT, lambda x, ok: 0.94 if 1.9 < float(x[MID, 0]) < 2.1 else 0.9399, away_name=6)
    out = play(r, 4.0, None)
    M = by_moment(out)
    assert [t for t, m in M.items() if m["alert"]] == [2.0]                     # tau inclusive, 0.9399 is not, no hold
    assert M[2.0]["name"] == 6 and not M[2.0]["student_alert"]                  # the model's own index of "away"
    t_seen, o = next((t, o) for t, o in out if o["moments"] and o["moments"][0]["t"] == 2.0)
    assert t_seen == pytest.approx(3.0) and o == {**o, "alert": True, "source": "away", "name": 6, "q": 0.94}


def test_fuse2_needs_tau_and_name():
    with pytest.raises(ValueError):
        FuseRunner(FakeTokenSource(), FakeStudent(lambda x, ok: ATT), TONES7, 0.97, away=lambda x, ok: 0.5, away_tau=0.94)


def pin_student(x, ok):
    v = float(x[MID, 0])
    a = 0.5 + 0.5 * math.sin(3.0 * v) * (0.6 + 0.4 * ok.mean())
    return [1 - a, 0.3 * a, 0.4 * a, 0.1 * a, 0.12 * a, 0.08 * a, 0.0] if v % 2.0 < 1.7 else [0.01, 0.3, 0, 0, 0, 0, 0.69]


def pin_outputs(r) -> str:
    shown = lambda t: 4 if 1.0 <= t < 1.6 else 1 if 3.0 <= t < 3.3 else NOT_SURE if t > 4.5 else 0
    out = []
    for k in range(120):
        t = k / 20
        if 2.3 <= t <= 2.7:                     # a gap: one moment has no mid tile (app_alert None)
            continue
        out.append(r.step(np.full((2, 2, 3), t, np.float32), t, {"shown": shown(t)}))
    return json.dumps(out)


def test_no_away_block_is_fuse_byte_identical():
    """The pin: without an away channel the runner's output is byte-identical to main's FUSE (7e454c2) on this fixture
    (20 moments: 6 student alerts, 5 app alerts, 1 missing mid tile; the hash was taken with main's ddd/fuse.py)."""
    s = pin_outputs(FuseRunner(FakeTokenSource(), FakeStudent(pin_student), TONES7, 0.9))
    assert hashlib.sha256(s.encode()).hexdigest() == "d95463b42831c7fb8eb1847467a95fcb147620501af8bb95982dd938676b5434"
    # and an away channel that never fires changes the decisions of no moment
    a = json.loads(pin_outputs(FuseRunner(FakeTokenSource(), FakeStudent(pin_student), TONES7, 0.9, away=lambda x, ok: 0.1,
                                          away_tau=0.94, away_name=4)))
    b = json.loads(s)
    strip = lambda o: [{k: m[k] for k in ("t", "s", "tiles", "student_alert", "app_alert", "alert", "name")} for m in o["moments"]]
    assert [strip(o) for o in a] == [strip(o) for o in b]
    assert [{k: o[k] for k in ("alert", "source", "name", "s", "t_moment")} for o in a] == \
           [{k: o[k] for k in ("alert", "source", "name", "s", "t_moment")} for o in b]


# ------------------------------------------------------------------------------- tiny synthetic ONNX fold models and heads
def tiny_onnx(path, k: int, seed: int):
    """A stand-in with the exported contract: x [1, 9, 5189] float32, ok [1, 9] bool -> logits [1, k]. Random, tiny."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper
    r = np.random.default_rng(seed)
    init = [numpy_helper.from_array(r.normal(0, 0.05, (D, k)).astype(np.float32), "W"),
            numpy_helper.from_array(r.normal(0, 0.5, (1, k)).astype(np.float32), "B"),
            numpy_helper.from_array(r.normal(0, 0.1, (1, k)).astype(np.float32), "C"),
            numpy_helper.from_array(np.array([1], np.int64), "ax")]
    nodes = [helper.make_node("ReduceMean", ["x"], ["xm"], axes=[1], keepdims=0),
             helper.make_node("MatMul", ["xm", "W"], ["h"]),
             helper.make_node("Cast", ["ok"], ["okf"], to=TensorProto.FLOAT),
             helper.make_node("ReduceSum", ["okf", "ax"], ["n"], keepdims=1),
             helper.make_node("Mul", ["n", "C"], ["nc"]),
             helper.make_node("Add", ["h", "B"], ["hb"]),
             helper.make_node("Add", ["hb", "nc"], ["logits"])]
    g = helper.make_graph(nodes, "tiny", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, TILES, D]),
                                          helper.make_tensor_value_info("ok", TensorProto.BOOL, [1, TILES])],
                          [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, k])], init)
    onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=10), path)
    return path


def test_ten_student_models_and_two_away_heads_from_the_model_json(tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    import ddd.fuse as fuse
    from test_record import FakeModel
    students = [tiny_onnx(tmp_path / f"s{i}.onnx", 7, i).name for i in range(10)]
    heads = [tiny_onnx(tmp_path / f"a{i}.onnx", 1, 100 + i).name for i in range(2)]
    model = FakeModel(alert_threshold=0.8, fuse={"student": students, "tau": 0.96, "away": {"heads": heads, "tau": 0.94}})
    model.json_path, model.feats = tmp_path / "m.json", {}
    monkeypatch.setattr(fuse, "face_tokens", lambda base, files: None)
    monkeypatch.setattr(fuse.config, "providers", lambda: ["CPUExecutionProvider"])
    r = runner_for(model, SmoothingConfig())
    assert isinstance(r, FuseRunner) and len(r.student.models) == 10 and len(r.away.models) == 2
    assert r.tau == 0.96 and r.away_tau == 0.94 and r.away_name == 4
    x = np.random.default_rng(7).normal(0, 1, (TILES, D)).astype(np.float32)
    ok = np.ones(TILES, bool)
    ok[:2] = False
    x[~ok] = 0
    each = [OnnxStudent(tmp_path / p, providers=["CPUExecutionProvider"])(x, ok) for p in students]
    assert len({tuple(np.round(e, 6)) for e in each}) == 10                     # ten different models
    np.testing.assert_allclose(r.student(x, ok), np.mean(each, axis=0), atol=1e-12)
    q = [OnnxAway(tmp_path / p, providers=["CPUExecutionProvider"])(x, ok) for p in heads]
    assert all(isinstance(v, float) and 0 < v < 1 for v in q)
    assert r.away(x, ok) == pytest.approx(np.mean(q), abs=1e-12)
    # an away block on a model without an "away" class has no name for its alert: refused
    nameless = FakeModel(alert_threshold=0.8, fuse={"student": students, "tau": 0.96, "away": {"heads": heads, "tau": 0.94}})
    nameless.meta["classes"] = nameless.info["classes"] = ["attentive", "phone", "eat_drink", "groom", "look", "yawn", "no_driver"]
    nameless.json_path = tmp_path / "m.json"
    with pytest.raises(ValueError):
        runner_for(nameless, SmoothingConfig())


def test_sigmoid_is_stable():
    assert sigmoid(0) == 0.5 and sigmoid(800) == 1.0 and sigmoid(-800) == 0.0
    assert sigmoid(2.0) == pytest.approx(1 / (1 + math.exp(-2.0)))


def test_session_records_the_away_block(tmp_path):
    from test_record import FakeModel, FakeSource
    from ddd.record import Recorder
    block = {"student": ["k0.onnx"], "tau": 0.96, "away": {"heads": ["a0.onnx", "a1.onnx"], "tau": 0.94}}
    model, cfg = FakeModel(alert_threshold=0.8, fuse=block), SmoothingConfig()
    rec = Recorder(tmp_path, FakeSource(), model, cfg, mode="batch")
    session = json.loads((rec.close() / "session.json").read_text(encoding="utf-8"))
    assert session["fuse"]["away"] == {"heads": ["a0.onnx", "a1.onnx"], "tau": 0.94, "combine": "mean"}
