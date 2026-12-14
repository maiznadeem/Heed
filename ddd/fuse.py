"""FUSE: the app's alert OR the temporal student's (OR, optionally, an away head's), per moment t:
    alert(t) = APP_REF alert(t)  OR  s(t) >= tau  [OR  q(t) >= tau_away]
- APP_REF: the app as shipped (alert mode); its shown class has a distracted tone. Untouched and never delayed.
- Student: a small temporal model over a strip of 9 per-frame tokens at t - 1 s ... t + 1 s, 0.25 s apart (tile 4 = t), so the
  decision for t exists once the frame at t + 1 s does. Token = W 3584 | FACEX 1536 | LMK56 56 | GEOM 13 (D = 5189), the
  training features' chain (W from the app model's own forward pass, the rest from ddd.face). Output: 7 probabilities over HEADS;
  with several fold models, the MEAN of their softmax probabilities. s = p_dis / (p_dis + p_attentive), p_dis = heads 1..5.
- Away channel (FUSE2, only with the `fuse` block's optional `away` block): away heads on the same strip, each one logit;
  q = the MEAN of their sigmoid probabilities.
- Name: the app's shown class when the app alerts, else the student's argmax among heads 1..5 when the student alerts, else
  (the away channel alone) the model's own "away" class.
- No idle gate and no hold on the student or away channel (the strip already spans 2 s): the record carries each grid moment's
  decision exactly as the rule gives it. Without an `away` block the runner and its record are FUSE's exactly.
ddd.fusev builds the verifier variant (FUSE_V) on the same strip plumbing. See docs/FUSE-SHIP.md."""
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

import math
import numpy as np

from . import config
from .model import W_NODE, alert_threshold, softmax, with_outputs
from .smoothing import DISTRACTED, NOT_SURE, distracted_share

STEP, TILES, MID = 0.25, 9, 4                     # strip grid: 9 tiles t - 1 s ... t + 1 s; the decision needs t + 1 s
D_W, D_FACEX, D_LMK, D_GEOM = 3584, 1536, 56, 13
D = D_W + D_FACEX + D_LMK + D_GEOM                # 5189, the store's column order
HEADS = ["attentive", "phone", "eat_drink", "groom", "away", "yawn", "no_driver"]
HEAD_TONES = ["ok", "phone", "warn", "warn", "warn", "warn", "idle"]
FACE_FILES = {"yunet": "yunet.onnx", "landmarker": "face_landmarker.task", "facex": "facex.onnx"}


def r5(x):
    return None if x is None else round(float(x), 5)


# ------------------------------------------------------------------------------------------------------------------ strips
@dataclass
class Strip:
    t: float              # the moment: the middle tile's grid time
    items: list           # TILES entries, prep(payload) of the tile's frame, or None when the tile has no frame
    t_ready: float        # stream time of the frame that completed the strip (>= t + 1 s)

    @property
    def ok(self) -> np.ndarray:
        return np.array([i is not None for i in self.items])


class StripBuffer:
    """(t, payload) at any frame rate -> complete strips on the 0.25 s grid. Pure, no clocks; t must rise.

    Grid slot g (time g * step) takes the frame nearest to it; a frame belongs to slot floor(t / step + 0.5), so it is within
    +-step/2 of it, and a slot with no frame is missing. Slot g is final once a frame with t >= g * step has arrived (every later
    frame is farther). Each final slot's payload goes through `prep` once (tokens are made at 4 Hz, whatever the fps), and the
    strip centred on slot g - half is emitted as soon as slot g is final. Strips before the first frame or with no tile at all
    are not emitted. Memory: the final slots of the last `keep_s` seconds plus the slots still open."""

    def __init__(self, prep: Callable[[Any], Any] = lambda f: f, step: float = STEP, tiles: int = TILES, keep_s: float = 3.0):
        self.prep, self.step, self.half = prep, step, tiles // 2
        self.keep = max(tiles, round(keep_s / step))
        self.open: dict[int, tuple[float, Any]] = {}   # slot -> (distance, payload): the nearest frame so far
        self.done: dict[int, Any] = {}                  # final slot -> prep(payload) or None
        self.next = self.first = self.last_t = None

    def push(self, t: float, payload) -> list[Strip]:
        if self.last_t is not None and t <= self.last_t:
            return []
        self.last_t = t
        g = math.floor(t / self.step + 0.5)
        if self.next is None:
            self.next = self.first = g
        d = abs(t - g * self.step)
        if g >= self.next and (g not in self.open or d < self.open[g][0]):
            self.open[g] = (d, payload)
        out, last = [], math.floor(t / self.step + 1e-9)
        while self.next <= last:
            s = self.next
            c = self.open.pop(s, None)
            self.done[s] = None if c is None else self.prep(c[1])
            self.done.pop(s - self.keep, None)
            self.next += 1
            cs = s - self.half
            if cs >= self.first:
                items = [self.done.get(k) for k in range(cs - self.half, cs + self.half + 1)]
                if any(i is not None for i in items):
                    out.append(Strip(cs * self.step, items, t))
        return out


# ------------------------------------------------------------------------------------------------------------------ tokens
class TokenSource(Protocol):
    def __call__(self, frame_bgr: np.ndarray, w: np.ndarray | None = None) -> np.ndarray | None:
        """-> float32 [D] token (W | FACEX | LMK56 | GEOM), or None when the frame gives none. w: the app's W for this frame."""


class FakeTokenSource:
    """Tests: fn(frame) -> token, default a constant vector of the frame's mean."""
    def __init__(self, fn=None):
        self.fn = fn or (lambda f: np.full(D, float(np.mean(f)), np.float32))

    def __call__(self, frame_bgr, w=None):
        return None if frame_bgr is None else self.fn(frame_bgr)


def w_session(onnx_path: str | Path, crop: config.CropConfig, providers=None) -> Callable:
    """frame -> W from a two-tower ONNX in a session of its own (tools; the app reads W from its own forward pass instead)."""
    import onnxruntime as ort
    from .model import preprocess
    so = ort.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = config.INTRA_OP_THREADS, 1
    s = ort.InferenceSession(with_outputs(Path(onnx_path), [W_NODE]), sess_options=so, providers=providers or config.providers())
    name = s.get_inputs()[0].name
    return lambda frame: s.run([W_NODE], {name: preprocess(frame, 224, crop)})[0][0]


class AppTokenSource:
    """The store's token for one frame: W (given, from the app model's forward pass on the 4:3 view, or w_fn(frame)) ++ the face
    part of ddd.face.FaceTokens on the same 4:3 view (the app's crop)."""
    def __init__(self, crop: config.CropConfig, face, w_fn: Callable | None = None):
        self.crop, self.face, self.w_fn = crop, face, w_fn

    def __call__(self, frame_bgr, w=None):
        if frame_bgr is None:
            return None
        if w is None:
            if self.w_fn is None:
                raise ValueError("no W for this frame: the app model must expose /feats/Concat_output_0 (fuse block)")
            w = self.w_fn(frame_bgr)
        x, y, cw, ch = self.crop.rect(frame_bgr.shape[1], frame_bgr.shape[0])
        return np.concatenate([np.asarray(w, np.float32), self.face(frame_bgr[y:y + ch, x:x + cw])])


def face_tokens(base: Path, files: dict):
    from .face import FaceTokens
    return FaceTokens(*(base / files[k] for k in ("yunet", "landmarker", "facex")))


# ----------------------------------------------------------------------------------------------------------------- student
class StudentModel(Protocol):
    def __call__(self, x: np.ndarray, ok: np.ndarray) -> np.ndarray:
        """x [TILES, D] float32 (zeros where not ok), ok [TILES] bool -> 7 probabilities over HEADS."""


class FakeStudent:
    def __init__(self, fn):
        self.fn = fn

    def __call__(self, x, ok):
        return np.asarray(self.fn(x, ok), np.float64)


def _session(path: str | Path, providers=None):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = 1, 1
    return ort.InferenceSession(str(path), sess_options=so, providers=providers or config.providers())


def _run(session, x, ok):
    return session.run(["logits"], {"x": np.asarray(x, np.float32)[None], "ok": np.asarray(ok, bool)[None]})[0][0]


class OnnxStudent:
    """One exported fold model: inputs x [1, TILES, D] float32 and ok [1, TILES] bool, output logits [1, 7] -> softmax."""
    def __init__(self, path: str | Path, providers=None):
        self.session = _session(path, providers)

    def __call__(self, x, ok):
        return softmax(_run(self.session, x, ok))


def sigmoid(z) -> float:
    return float(np.exp(-np.logaddexp(0.0, -float(z))))


class OnnxAway:
    """One exported away head: the student's inputs, output logits [1, 1] -> its sigmoid probability (a float)."""
    def __init__(self, path: str | Path, providers=None):
        self.session = _session(path, providers)

    def __call__(self, x, ok):
        return sigmoid(_run(self.session, x, ok)[0])


class MeanStudent:
    """The SHIP student: the mean of the fold models' softmax probabilities (one model = that model alone). Over away heads
    (OnnxAway) it is the mean of their sigmoid probabilities, q."""
    def __init__(self, models: list):
        self.models = models

    def __call__(self, x, ok):
        return np.mean([m(x, ok) for m in self.models], axis=0)


def share(p) -> float:
    """s = sum(p[1:6]) / (sum(p[1:6]) + p[0]); 0 when both are 0. The no_driver head is in p, not in s."""
    return distracted_share(p, HEAD_TONES) or 0.0


def app_alert(state: dict, tones: list[str]) -> bool:
    """APP_REF: the app (alert mode) shows a class with a distracted tone."""
    return state["shown"] != NOT_SURE and tones[state["shown"]] in DISTRACTED


# ------------------------------------------------------------------------------------------------------------------ runner
class StripRunner:
    """Per app frame: the frame (+ the app's W and alert state for it) goes into the strip buffer; each grid tile is made once
    (token, app alert, app class, then whatever extra(frame) adds); each strip that completes is yielded as (strip, x, ok)."""
    key = ""

    def __init__(self, tokens: TokenSource, student: StudentModel, tones: list[str], w_of: Callable | None = None):
        self.tokens, self.student, self.tones, self.w_of = tokens, student, tones, w_of
        self.buf = StripBuffer(self._prep)

    def extra(self, frame) -> tuple:
        return ()

    def _prep(self, p):
        frame, w, app, name = p
        return (self.tokens(frame, w), app, name, *self.extra(frame))

    def strips(self, frame, t: float, state: dict):
        payload = (frame, None if self.w_of is None else self.w_of(), app_alert(state, self.tones), state["shown"])
        for strip in self.buf.push(t, payload):
            ok = np.array([i is not None and i[0] is not None for i in strip.items])
            if ok.any():
                x = np.zeros((TILES, D), np.float32)
                for k in np.flatnonzero(ok):
                    x[k] = strip.items[k][0]
                yield strip, x, ok

    def close(self):
        pass


class FuseRunner(StripRunner):
    """FUSE (FUSE2 with an away channel). step() -> state["fuse"]:
    - "moments": every grid moment decided on this frame (usually 0 or 1), each {t, s, tiles, student_alert, app_alert, alert,
      name}: the full FUSE decision for that moment, with the app's state of the frame at the moment's own tile (None when that
      tile has no frame; then alert = student_alert). This is the per-grid record.
    - "alert", "source" ("app" | "student" | None), "name": what to show now = the app's state of this frame OR the latest
      moment's student alert (which is 1 s old: the look-ahead); "s" and "t_moment" of that latest moment.
    With an away channel (`away`: strip -> q, `away_tau`, `away_name` = the model's class index of "away"), each moment also
    has "q" and "away_alert" (q >= away_tau), alert = app OR student OR away, and the name is away_name when the away channel
    alone alerts; "source" can be "away" and the live state has "q". Without one, the output is FUSE's exactly."""
    key = "fuse"

    def __init__(self, tokens, student, tones, tau: float, w_of=None, away=None, away_tau: float | None = None,
                 away_name: int | None = None):
        super().__init__(tokens, student, tones, w_of)
        self.tau, self.last = tau, None
        self.away, self.away_tau, self.away_name = away, away_tau, away_name
        if away is not None and (away_tau is None or away_name is None):
            raise ValueError("an away channel needs away_tau and away_name")

    def step(self, frame, t: float, state: dict) -> dict:
        moments = []
        for strip, x, ok in self.strips(frame, t, state):
            p = np.asarray(self.student(x, ok), np.float64)
            s, mid = share(p), strip.items[MID]
            stu, app = s >= self.tau, (None if mid is None else bool(mid[1]))
            sname = 1 + int(np.argmax(p[1:6]))
            if self.away is None:
                name = mid[2] if app else sname if stu else -1
                moments.append({"t": r5(strip.t), "s": r5(s), "tiles": int(ok.sum()), "student_alert": bool(stu),
                                "app_alert": app, "alert": bool(app or stu), "name": int(name)})
            else:
                q = float(self.away(x, ok))
                aw = q >= self.away_tau
                name = mid[2] if app else sname if stu else self.away_name if aw else -1
                moments.append({"t": r5(strip.t), "s": r5(s), "q": r5(q), "tiles": int(ok.sum()), "student_alert": bool(stu),
                                "away_alert": bool(aw), "app_alert": app, "alert": bool(app or stu or aw), "name": int(name)})
            self.last = (moments[-1], sname)
        app = app_alert(state, self.tones)
        m = self.last[0] if self.last else {}
        stu, aw = bool(m.get("student_alert")), bool(m.get("away_alert"))
        src = "app" if app else "student" if stu else "away" if aw else None
        name = int(state["shown"]) if app else self.last[1] if stu else self.away_name if aw else -1
        out = {"alert": src is not None, "source": src, "name": name, "s": m.get("s"), "t_moment": m.get("t"), "moments": moments}
        if self.away is not None:
            out["q"] = m.get("q")
        return out


# ------------------------------------------------------------------------------------------------------------------ config
def _face_files(c: dict, block: str) -> dict:
    f = c.get("face") or {}
    if not isinstance(f, dict) or set(f) - set(FACE_FILES):
        raise ValueError(f"{block}.face: only {sorted(FACE_FILES)} (file names relative to the model JSON), not {f!r}")
    return {**FACE_FILES, **{k: str(v) for k, v in f.items()}}


def _away_config(c) -> dict:
    if not isinstance(c, dict) or set(c) - {"heads", "tau", "combine"}:
        raise ValueError(f"fuse.away: unknown keys or not an object: {c!r}")
    heads = c.get("heads")
    if not isinstance(heads, list) or not heads or not all(isinstance(p, str) and p for p in heads):
        raise ValueError(f"fuse.away.heads must be a non-empty list of paths, not {heads!r}")
    if isinstance(c.get("tau"), bool) or not isinstance(c.get("tau"), (int, float)) or not 0 < c["tau"] < 1:
        raise ValueError(f"fuse.away.tau must be a number in (0, 1), not {c.get('tau')!r}")
    if c.get("combine", "mean") != "mean":
        raise ValueError(f"fuse.away.combine: only 'mean', not {c['combine']!r}")
    return {"heads": list(heads), "tau": float(c["tau"]), "combine": "mean"}


def fuse_config(meta: dict) -> dict | None:
    """The model JSON's optional `fuse` block (paths relative to the JSON); None when absent (the feature is off):
        "fuse": {"student": ["<k0>.onnx", "<k1>.onnx"], "tau": 0.97, "combine": "mean",
                 "face": {"yunet": "yunet.onnx", "landmarker": "face_landmarker.task", "facex": "facex.onnx"},
                 "away": {"heads": ["<a0>.onnx", "<a1>.onnx"], "tau": 0.94, "combine": "mean"}}
    `student` is one path or a list (the mean of their softmax probabilities); `tau` is required; `face` is optional
    (these defaults). `away` is optional (FUSE2): `heads` (a non-empty list, the mean of their sigmoid probabilities) and `tau`
    are required, `combine` is only "mean". Without `away` the parsed block is FUSE's exactly (no `away` key)."""
    c = meta.get("fuse")
    if c is None:
        return None
    if not isinstance(c, dict) or set(c) - {"student", "tau", "combine", "face", "away"}:
        raise ValueError(f"fuse: unknown keys or not an object: {c!r}")
    st = [c["student"]] if isinstance(c.get("student"), str) else list(c.get("student") or [])
    if not st or not all(isinstance(p, str) and p for p in st):
        raise ValueError(f"fuse.student must be a path or a non-empty list of paths, not {c.get('student')!r}")
    if not isinstance(c.get("tau"), (int, float)) or not 0 < c["tau"] < 1:
        raise ValueError(f"fuse.tau must be a number in (0, 1), not {c.get('tau')!r}")
    if c.get("combine", "mean") != "mean":
        raise ValueError(f"fuse.combine: only 'mean', not {c['combine']!r}")
    out = {"student": st, "tau": float(c["tau"]), "combine": "mean", "face": _face_files(c, "fuse")}
    if "away" in c:
        out["away"] = _away_config(c["away"])
    return out


def runner_for(model, smoothing: config.SmoothingConfig, live: bool = True) -> StripRunner | None:
    """The FUSE (FUSE2 with `fuse.away`) or FUSE_V runner a model JSON asks for, or None (no block: the app exactly as before). Both OR with the app's
    alert mode, so the model needs `alert_threshold`; the app model gives W from its own forward pass (Model.feats)."""
    meta = model.meta
    if "fuse" in meta and "fusev" in meta:
        raise ValueError("a model JSON has either a fuse or a fusev block, not both")
    if "fuse" not in meta and "fusev" not in meta:
        return None
    if alert_threshold(meta) is None:
        raise ValueError("fuse / fusev need the model's alert mode (alert_threshold)")
    if "fusev" in meta:
        from .fusev import from_model
        return from_model(model, smoothing, live)
    c, base = fuse_config(meta), Path(model.json_path).parent
    away = {}
    if "away" in c:
        if "away" not in model.info["classes"]:
            raise ValueError("fuse.away needs an 'away' class in the model's classes (its name for an away-only alert)")
        away = {"away": MeanStudent([OnnxAway(base / p) for p in c["away"]["heads"]]), "away_tau": c["away"]["tau"],
                "away_name": model.info["classes"].index("away")}
    tokens = AppTokenSource(model.crop, face_tokens(base, c["face"]))
    return FuseRunner(tokens, MeanStudent([OnnxStudent(base / p) for p in c["student"]]), model.info["tones"], c["tau"],
                      w_of=lambda: model.feats.get(W_NODE), **away)
