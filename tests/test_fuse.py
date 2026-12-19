import json

import numpy as np
import pytest

from ddd.config import CropConfig, SmoothingConfig
from ddd.fuse import (D, FACE_FILES, MID, TILES, AppTokenSource, FakeStudent, FakeTokenSource, FuseRunner, MeanStudent,
                      StripBuffer, fuse_config, runner_for, share)
from ddd.smoothing import NOT_SURE, still_frames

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
    assert c["student"] == ["fuse_student_k0.onnx", "fuse_student_k1.onnx"] and c["tau"] == 0.97 and c["face"]["facex"] == "driver_clip.onnx"
    assert alert_threshold(meta) == 0.8 and class_info(meta)["tones"] == TONES7


# ------------------------------------------------------------------------------------------------------------- stills
def spy_runner(student_fn, tau=0.97):
    """A FuseRunner that keeps every scored strip and every (x, ok) the student saw, with the probabilities it gave."""
    r, seen = runner(student_fn, tau), []
    score = r.student
    r.student = lambda x, ok: seen.append((x.copy(), ok.copy(), score(x, ok))) or seen[-1][2]
    moment, r.scored = r._moment, []
    r._moment = lambda strip, x, ok: r.scored.append(strip) or moment(strip, x, ok)
    return r, seen


def hashed(x, ok):
    """A student whose probabilities depend on every bit of x and ok (so equal outputs mean equal inputs)."""
    v = np.frombuffer(x.tobytes() + ok.tobytes(), np.uint8).astype(np.float64)
    p = np.abs(np.sin(np.arange(1, 8) * (1 + v @ np.cos(np.arange(len(v)) * 0.001))))
    return p / p.sum()




def mid_only(strip_items):
    """Only the middle tile has a token (a video slot pushed with no frame holds (None, app, class); a still's holds None)."""
    return [k for k, i in enumerate(strip_items) if i is not None and i[0] is not None] == [MID]


def test_fuse_photo_one_strip_mid_tile_only_at_t0():
    frame = np.random.default_rng(1).uniform(0, 255, (6, 8, 3)).astype(np.float32)
    r, seen = spy_runner(lambda x, ok: DIS)
    o = r.photo(frame, {"shown": 0})
    assert o["moments"] == [{"t": 0.0, "s": round(0.97 / 0.98, 5), "tiles": 1, "student_alert": True, "app_alert": False,
                             "alert": True, "name": 2}]
    assert o["alert"] and o["source"] == "student" and o["name"] == 2 and o["t_moment"] == 0.0
    (strip,) = r.scored
    tile = r._prep((frame, None, False, 0))
    assert strip.t == 0.0 and len(strip.items) == TILES and mid_only(strip.items)
    assert strip.items[MID][1:] == tile[1:] and np.array_equal(strip.items[MID][0], tile[0])
    (x, ok, _), = seen
    assert ok.tolist() == [k == MID for k in range(TILES)] and np.array_equal(x[MID], tile[0])
    assert not x[np.arange(TILES) != MID].any()                # the missing tiles go to the student as zeros, masked
    again = r.photo(frame, {"shown": 0})                       # a looped still: scored once, no second moment
    assert again["moments"] == [] and again["t_moment"] == 0.0 and len(seen) == 1


def test_fuse_photo_equals_video_strip_with_only_the_middle_slot():
    frame = np.random.default_rng(2).uniform(0, 255, (6, 8, 3)).astype(np.float32)
    for shown in (0, 4):                                       # the app attentive, then the app alerting (it names the moment)
        photo, ps = spy_runner(hashed, tau=0.2)
        video, vs = spy_runner(hashed, tau=0.2)
        (mp,) = photo.photo(frame, {"shown": shown})["moments"]
        mv = [m for k in range(TILES) for m in video.step(frame if k == MID else None, k * 0.25, {"shown": shown})["moments"]]
        at = [i for i, m in enumerate(mv) if m["t"] == MID * 0.25]
        assert len(at) == 1 and mv[at[0]]["tiles"] == 1 and mid_only(video.scored[at[0]].items)
        assert {**mp, "t": None} == {**mv[at[0]], "t": None}
        (xp, okp, pp), (xv, okv, pv) = ps[0], vs[at[0]]
        assert xp.tobytes() == xv.tobytes() and okp.tobytes() == okv.tobytes()
        assert pp.tobytes() == pv.tobytes()                    # bit-for-bit on the student's probabilities


def test_processor_still_with_fuse(tmp_path):
    from test_record import FakeModel, FakeSource
    from ddd.core import Processor
    from ddd.record import Recorder
    model, cfg = FakeModel(alert_threshold=0.8, fuse={"student": "k.onnx", "tau": 0.97}), SmoothingConfig()
    frame = np.zeros((4, 4, 3), np.uint8)
    one = Processor(model, cfg, Recorder(tmp_path / "s", FakeSource(), model, cfg, mode="batch"), runner(lambda x, ok: ATT),
                    still=True).step(frame, 0.0, 0)
    assert [m["t"] for m in one["fuse"]["moments"]] == [0.0] and one["fuse"]["moments"][0]["tiles"] == 1
    vid = Processor(model, cfg, Recorder(tmp_path / "v", FakeSource(), model, cfg, mode="batch"), runner(lambda x, ok: ATT))
    states = [vid.step(frame, k / 10, k) for k in range(5)]   # a multi-frame source: no extra moment, none before t + 1 s
    assert all(s["fuse"]["moments"] == [] for s in states)
    ref = runner(lambda x, ok: ATT)
    assert [s["fuse"] for s in states] == [ref.step(frame, k / 10, s) for k, s in enumerate(states)]


def test_processor_still_without_fuse_unchanged(tmp_path):
    from test_record import FakeModel, FakeSource
    from ddd.core import Processor
    from ddd.record import Recorder
    cfg = SmoothingConfig()
    for extra in ({}, {"alert_threshold": 0.8}):
        model = FakeModel(**extra)
        a = Processor(model, cfg, Recorder(tmp_path / f"a{len(extra)}", FakeSource(), model, cfg, mode="batch"))
        b = Processor(model, cfg, Recorder(tmp_path / f"b{len(extra)}", FakeSource(), model, cfg, mode="batch"), still=True)
        drop = lambda s: {k: v for k, v in s.items() if k != "fps"}
        assert drop(a.step(None, 0.0, 0)) == drop(b.step(None, 0.0, 0))
        assert "fuse" not in b.step(None, 0.1, 1)


# ------------------------------------------------------------------------------------------------------- still decoding
def imdecode(p):
    """The scoreboard's / training store's photo reader for 8-bit files: cv2.imdecode on the file bytes, IMREAD_COLOR."""
    import cv2
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def photo(rng, h=48, w=64):
    import cv2
    return cv2.GaussianBlur(rng.integers(0, 256, (h, w, 3), np.uint8), (5, 5), 2)


def test_open_source_still_flag(tmp_path):
    import cv2
    from ddd.source import open_source
    for name in ("p.jpg", "p.png"):
        cv2.imwrite(str(tmp_path / name), np.full((48, 64, 3), 100, np.uint8))
    w = cv2.VideoWriter(str(tmp_path / "v.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for k in range(5):
        w.write(np.full((48, 64, 3), 40 * k, np.uint8))
    w.release()
    got = {}
    for name in ("p.jpg", "p.png", "v.avi"):
        s = open_source(str(tmp_path / name))
        got[name] = s.still
        s.release()
    assert got == {"p.jpg": True, "p.png": True, "v.avi": False}


def test_still_decodes_like_read_image(tmp_path):
    import cv2
    from ddd.source import open_source
    rng = np.random.default_rng(5)
    for name, params in (("130.jpeg", [cv2.IMWRITE_JPEG_QUALITY, 80]), ("a.jpg", [cv2.IMWRITE_JPEG_QUALITY, 95]), ("b.png", [])):
        cv2.imwrite(str(tmp_path / name), photo(rng, 60, 100), params)
    cv2.imwrite(str(tmp_path / "131.jpeg"), photo(rng, 60, 100))         # a numbered sibling: never part of the still
    for name in ("130.jpeg", "a.jpg", "b.png"):
        s = open_source(str(tmp_path / name))
        ok, f = s.cap.read()
        assert s.still and ok and f.dtype == np.uint8 and f.tobytes() == imdecode(tmp_path / name).tobytes()
        assert (s.width, s.height, s.frame_count, s.fps) == (100, 60, 1, 30.0)
        assert s.cap.read() == (False, None) and not s.cap.grab()       # one frame per pass
        s.rewind()
        ok2, f2 = s.cap.read()                                         # a looped still: the same frame again
        assert ok2 and f2.tobytes() == f.tobytes()
        s.release()


def test_still_16bit_tif_stretch(tmp_path):
    import cv2
    from ddd.source import open_source
    a = (np.random.default_rng(6).uniform(0, 4000, (40, 50))).astype(np.uint16)
    cv2.imwrite(str(tmp_path / "ir.tif"), a)
    lo, hi = np.percentile(a.astype(np.float32), (1, 99))
    g = np.clip((a.astype(np.float32) - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    s = open_source(str(tmp_path / "ir.tif"))
    ok, f = s.cap.read()
    s.release()
    assert s.still and ok and f.shape == (40, 50, 3) and all(np.array_equal(f[:, :, c], g) for c in range(3))


def test_video_decoding_unchanged(tmp_path):
    import cv2
    from ddd.source import open_source
    w = cv2.VideoWriter(str(tmp_path / "v.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    rng = np.random.default_rng(7)
    for _ in range(4):
        w.write(photo(rng))
    w.release()
    s, ref = open_source(str(tmp_path / "v.avi")), cv2.VideoCapture(str(tmp_path / "v.avi"))
    assert isinstance(s.cap, cv2.VideoCapture) and not s.still and s.fps == ref.get(cv2.CAP_PROP_FPS)
    for _ in range(5):
        (a_ok, a), (b_ok, b) = s.cap.read(), ref.read()
        assert a_ok == b_ok and (not a_ok or a.tobytes() == b.tobytes())
    s.release()
    ref.release()


def test_batch_still_app_and_fuse_see_the_read_image_frame(tmp_path, monkeypatch):
    """ddd.batch on a JPEG still: the app model and the FUSE token both get read_image's frame once, one 1-tile moment."""
    import json
    import cv2
    import ddd.batch as B
    from test_record import FakeModel
    rng = np.random.default_rng(8)
    cv2.imwrite(str(tmp_path / "130.jpeg"), photo(rng, 60, 100), [cv2.IMWRITE_JPEG_QUALITY, 80])
    cv2.imwrite(str(tmp_path / "131.jpeg"), photo(rng, 60, 100))
    seen = {"model": [], "token": []}

    class Seeing(FakeModel):
        def infer(self, frame):
            seen["model"].append(frame.copy())
            return super().infer(frame)

    model = Seeing(alert_threshold=0.8, fuse={"student": "k.onnx", "tau": 0.97})
    tokens = FakeTokenSource(lambda f: seen["token"].append(f.copy()) or np.full(D, float(np.mean(f)), np.float32))
    monkeypatch.setattr(B, "Model", lambda arg, crop=None: model)
    monkeypatch.setattr(B, "runner_for", lambda m, s, live=True, fps=None: FuseRunner(tokens, FakeStudent(lambda x, ok: DIS), TONES7, 0.97))
    folder = B.run(str(tmp_path / "130.jpeg"), "fake", tmp_path / "out", progress=False)
    rows = [json.loads(l) for l in (folder / "frames.jsonl").read_text(encoding="utf-8").splitlines()]
    ref = imdecode(tmp_path / "130.jpeg")
    assert len(rows) == still_frames(SmoothingConfig(), 30.0) and len(seen["model"]) == 1 and len(seen["token"]) == 1
    assert seen["model"][0].tobytes() == ref.tobytes() and seen["token"][0].tobytes() == ref.tobytes()
    (m,) = rows[0]["fuse"]["moments"]
    assert m["t"] == 0.0 and m["tiles"] == 1 and m["student_alert"] and all(r["fuse"]["moments"] == [] for r in rows[1:])


# ------------------------------------------------------------------------------------------------------- a still's hold
class Const:
    """FakeModel (test_record) with constant probabilities, counting its inferences."""
    def __new__(cls, probs, **extra):
        from test_record import FakeModel

        class M(FakeModel):
            calls = 0

            def infer(self, frame):
                M.calls += 1
                return np.asarray(probs, np.float64), 1.0
        return M(**extra)


def batch_still(tmp_path, monkeypatch, probs, student=None, smoothing=SmoothingConfig(), name="p.jpg"):
    """ddd.batch.run on a JPEG still with a constant-probability model; student = None runs the app alone (no fuse block)."""
    import cv2
    import ddd.batch as B
    tmp_path.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(tmp_path / name), photo(np.random.default_rng(9), 60, 100))
    extra = {"alert_threshold": 0.8} | ({"fuse": {"student": "k.onnx", "tau": 0.97}} if student else {})
    model, seen = Const(probs, **extra), []
    monkeypatch.setattr(B, "Model", lambda arg, crop=None: model)
    if student:
        stu = FakeStudent(lambda x, ok: seen.append(1) or student)
        monkeypatch.setattr(B, "runner_for", lambda m, s, live=True, fps=None: FuseRunner(FakeTokenSource(), stu, TONES7, 0.97))
    folder = B.run(str(tmp_path / name), "fake", tmp_path / "out", smoothing=smoothing, progress=False)
    rows = [json.loads(l) for l in (folder / "frames.jsonl").read_text(encoding="utf-8").splitlines()]
    return rows, json.loads((folder / "session.json").read_text(encoding="utf-8")), type(model).calls, len(seen)


APP_DIS = [0.02, 0.97, 0.01, 0, 0, 0, 0]       # the app: phone, distracted share 0.98 >= 0.8


def test_still_frames_rule():
    from ddd.smoothing import still_frames
    assert still_frames(SmoothingConfig(), 30.0) == 17                                  # 0.5 s: t = 0 .. 16/30 = 0.533 s
    assert still_frames(SmoothingConfig(min_hold=0.3, name_hold=0.2), 30.0) == 17       # the hold is min_hold + name_hold
    assert still_frames(SmoothingConfig(min_hold=1.0, name_hold=0.5), 30.0) == 47
    assert still_frames(SmoothingConfig(), 29.97) == 16 and still_frames(SmoothingConfig(), 10.0) == 7
    for cfg, fps in ((SmoothingConfig(), 30.0), (SmoothingConfig(min_hold=0.7, name_hold=0.3), 25.0),
                     (SmoothingConfig(), 29.97), (SmoothingConfig(min_hold=0.0), 30.0)):
        n, hold = still_frames(cfg, fps), cfg.min_hold + cfg.name_hold
        assert (n - 1) / fps > hold and (n - 2) / fps <= hold + 1e-9                  # the last frame is the first one past it


def test_photo_alerts_with_the_apps_class_fuse_off(tmp_path, monkeypatch):
    """(a) FUSE off: a single photo now reaches the app's decision (before: one row, shown NOT_SURE, no alert)."""
    rows, session, infers, _ = batch_still(tmp_path, monkeypatch, APP_DIS)
    assert len(rows) == session["source"]["still_frames"] == 17 and infers == 1
    assert [r["src_frame"] for r in rows] == [0] * 17 and rows[-1]["t"] == round(16 / 30, 5)
    assert rows[0]["shown"] == NOT_SURE and rows[14]["shown"] == NOT_SURE and rows[15]["shown"] == 1 == rows[-1]["shown"]
    assert all("fuse" not in r for r in rows) and [r["event"]["class"] for r in rows if r["event"]] == [1]
    assert session["frames_processed"] == 17 and session["mean_infer_ms"] == 1.0


def test_photo_alerts_with_the_apps_class_fuse_on(tmp_path, monkeypatch):
    """(b) FUSE on: the same alert, named with the app's class; the student moment is made exactly once."""
    for k, student in enumerate((ATT, DIS)):                   # DIS: the student alerts too and would name eat_drink (2)
        rows, session, infers, scored = batch_still(tmp_path / str(k), monkeypatch, APP_DIS, student)
        last = rows[-1]["fuse"]
        assert len(rows) == 17 and infers == 1 and scored == 1
        assert sum(len(r["fuse"]["moments"]) for r in rows) == 1 and len(rows[0]["fuse"]["moments"]) == 1
        assert rows[-1]["shown"] == 1 and last["alert"] and last["source"] == "app" and last["name"] == 1
        assert last["t_moment"] == 0.0 and last["s"] == round(share(np.array(student)), 5)
    rows, *_ = batch_still(tmp_path / "student", monkeypatch, [0.9, 0.04, 0.02, 0.01, 0.01, 0.01, 0.01], DIS)
    assert rows[-1]["shown"] == 0 and rows[-1]["fuse"] | {"moments": []} == {
        "alert": True, "source": "student", "name": 2, "s": round(share(np.array(DIS)), 5), "t_moment": 0.0, "moments": []}


def test_attentive_photo_no_alert_either_way(tmp_path, monkeypatch):
    """(c) constant attentive probabilities: no alert with FUSE off or on (the app shows attentive once the hold has run)."""
    att = [0.95, 0.01, 0.01, 0.01, 0.01, 0.005, 0.005]
    rows, *_ = batch_still(tmp_path / "off", monkeypatch, att)
    assert rows[-1]["shown"] == 0 and [r["event"]["class"] for r in rows if r["event"]] == [0]
    rows, _, _, scored = batch_still(tmp_path / "on", monkeypatch, att, ATT)
    assert rows[-1]["shown"] == 0 and scored == 1 and not any(r["fuse"]["alert"] for r in rows)


def test_still_hold_uses_the_callers_smoothing(tmp_path, monkeypatch):
    """(e) the frames fed = still_frames of the smoothing config in use, at the still's fps (30)."""
    cfg = SmoothingConfig(min_hold=1.0, name_hold=0.5)
    rows, session, infers, _ = batch_still(tmp_path, monkeypatch, APP_DIS, smoothing=cfg)
    assert len(rows) == session["source"]["still_frames"] == still_frames(cfg, 30.0) == 47 and infers == 1
    assert rows[29]["shown"] == NOT_SURE and rows[30]["shown"] == 1 == rows[-1]["shown"]   # min_hold 1 s = frame 30


def test_video_batch_unchanged_no_extra_frames(tmp_path, monkeypatch):
    """(d) a video file: every frame once, src_frame = frame index, t = index / fps, no still_frames, one inference a frame."""
    import cv2
    import ddd.batch as B
    w = cv2.VideoWriter(str(tmp_path / "v.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    rng = np.random.default_rng(10)
    for _ in range(6):
        w.write(photo(rng))
    w.release()
    model = Const(APP_DIS, alert_threshold=0.8)
    monkeypatch.setattr(B, "Model", lambda arg, crop=None: model)
    folder = B.run(str(tmp_path / "v.avi"), "fake", tmp_path / "out", progress=False)
    rows = [json.loads(l) for l in (folder / "frames.jsonl").read_text(encoding="utf-8").splitlines()]
    session = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    assert len(rows) == 6 == type(model).calls and [r["src_frame"] for r in rows] == list(range(6))
    assert [r["t"] for r in rows] == [k / 10 for k in range(6)] and "still_frames" not in session["source"]
    assert rows[4]["shown"] == NOT_SURE and rows[5]["shown"] == 1            # the video's own hold: 0.5 s = frame 5


def test_live_pipeline_still_holds_without_loop(tmp_path):
    """The live pipeline on a still without --loop: still_frames frames, none skipped, the last one shows the app's class."""
    import cv2
    from ddd.pipeline import Pipeline
    from ddd.record import Recorder
    from ddd.source import open_source
    cv2.imwrite(str(tmp_path / "p.png"), photo(np.random.default_rng(11)))
    src, model, cfg = open_source(str(tmp_path / "p.png")), Const(APP_DIS, alert_threshold=0.8), SmoothingConfig()
    rec, got = Recorder(tmp_path / "out", src, model, cfg, mode="live"), []
    pipe = Pipeline(src, model, cfg, rec, lambda state, jpeg: got.append(state), lambda s: None)
    pipe.run()                                              # in this thread: 17 frames paced at 30 fps, then "ended"
    assert pipe.status == "ended" and len(got) == 17 and type(model).calls == 1 and not rec.skipped
    assert [s["src_frame"] for s in got] == [0] * 17 and got[-1]["shown"] == 1 and got[14]["shown"] == NOT_SURE
