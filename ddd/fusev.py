"""FUSE_V (EXPERIMENTAL, off unless a model JSON has a "fusev" block; its verifier runtime is not included, so it cannot run
yet): the app's alert OR a VERIFIED temporal student. It did not pass the evaluation FUSE passed; kept, separate from FUSE (ddd.fuse),
for further work. Per moment t:
    alert(t) = APP_REF alert(t)  OR  (student s(t) >= s_low  AND  verifier p_yes >= v_min)
- Student and strips: ddd.fuse (the same 9-tile strip, tokens and student).
- Verifier: a slow vision-language model asked "Is the driver distracted?" on strip tiles 0, 2, 4, 6, 8 (the app's 4:3 view at
  448 x 336). It runs in one background thread, only when the student triggers, debounced per episode.
See docs/FUSE-SHIP.md for the design and what is still stubbed."""
import logging
import queue
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from . import config
from .fuse import W_NODE, AppTokenSource, OnnxStudent, StripRunner, _face_files, app_alert, face_tokens, share

log = logging.getLogger("ddd")

VERIFIER_TILES = (0, 2, 4, 6, 8)                  # t - 1, -0.5, 0, +0.5, +1 s
VERIFIER_SIZE, VERIFIER_JPEG = (448, 336), 90     # the verifier's frames: app 4:3 view, INTER_AREA, JPEG q90 (as it was trained)
KNOBS = {"s_low": 0.5, "v_min": 0.5, "recheck_s": 4.0, "episode_gap_s": 1.0}


def verifier_view(frame_bgr: np.ndarray, crop: config.CropConfig) -> np.ndarray:
    """The verifier's frame: the app's 4:3 view, INTER_AREA to 448 x 336, through JPEG q90 like its training frames. BGR."""
    x, y, w, h = crop.rect(frame_bgr.shape[1], frame_bgr.shape[0])
    v = cv2.resize(frame_bgr[y:y + h, x:x + w], VERIFIER_SIZE, interpolation=cv2.INTER_AREA)
    return cv2.imdecode(cv2.imencode(".jpg", v, [cv2.IMWRITE_JPEG_QUALITY, VERIFIER_JPEG])[1], cv2.IMREAD_COLOR)


# ---------------------------------------------------------------------------------------------------------------- verifier
class Verifier(Protocol):
    def __call__(self, frames: list[np.ndarray]) -> float:
        """5 BGR 448 x 336 frames (VERIFIER_TILES) -> p_yes("distracted")."""


class FakeVerifier:
    """Tests: p_yes (a number or fn(frames)), after `latency` seconds and after `gate` is set (when given)."""
    def __init__(self, p_yes=0.9, latency=0.0, gate: threading.Event | None = None):
        self.p_yes, self.latency, self.gate, self.calls = p_yes, latency, gate, 0

    def __call__(self, frames):
        self.calls += 1
        if self.gate is not None:
            self.gate.wait(5)
        if self.latency:
            time.sleep(self.latency)
        return float(self.p_yes(frames) if callable(self.p_yes) else self.p_yes)


def load_verifier(path: str | Path) -> Verifier:
    raise NotImplementedError(f"FUSE_V verifier runtime is not ported yet ({path}): Qwen3-VL-2B with its LoRA merged, "
                              "score = sigmoid(logit 'yes' - logit 'no') at the answer position. See docs/FUSE-SHIP.md.")


class AsyncVerifier:
    """One verifier worker and a queue of one: submit(key, frames) returns False while a check is in flight. Answers are kept by
    key (the episode id), the last `keep` keys; a re-check replaces its key's answer when it lands, and a failed check (logged)
    keeps the previous one. background=False runs each check inline in submit (batch runs: the same answers on any machine)."""
    def __init__(self, verifier: Verifier, clock=time.monotonic, keep: int = 8, background: bool = True):
        self.verifier, self.clock, self.keep = verifier, clock, keep
        self.cv = threading.Condition()
        self.inflight = None
        self.results: OrderedDict = OrderedDict()      # key -> p_yes
        self.latencies: list[float] = []               # seconds per check, submit to answer
        self.q: queue.Queue = queue.Queue(maxsize=1)
        self.thread = threading.Thread(target=self._run, name="ddd-fusev-verifier", daemon=True) if background else None
        if self.thread:
            self.thread.start()

    def submit(self, key, frames) -> bool:
        with self.cv:
            if self.inflight is not None:
                return False
            self.inflight = key
        if self.thread:
            self.q.put_nowait((key, frames, self.clock()))
        else:
            self._check(key, frames, self.clock())
        return True

    def _run(self):
        while (job := self.q.get()) is not None:
            self._check(*job)

    def _check(self, key, frames, t0):
        try:
            p = float(self.verifier(frames))
        except Exception:
            log.exception("FUSE_V verifier failed")
            p = None
        with self.cv:
            if p is not None:
                self.results[key] = p
                self.results.move_to_end(key)
                while len(self.results) > self.keep:
                    self.results.popitem(last=False)
            self.latencies.append(self.clock() - t0)
            self.inflight = None
            self.cv.notify_all()

    def result(self, key) -> float | None:
        with self.cv:
            return self.results.get(key)

    def pending(self, key) -> bool:
        return self.inflight is not None and self.inflight == key

    def forget(self, key) -> None:
        with self.cv:
            self.results.pop(key, None)

    def wait_idle(self, timeout: float = 5.0) -> bool:
        with self.cv:
            return self.cv.wait_for(lambda: self.inflight is None, timeout)

    def close(self):
        if self.thread:
            self.q.put(None)
            self.thread.join(5)


# ------------------------------------------------------------------------------------------------------------------- fuse
def student_idle(p) -> bool:
    """alert_state's idle rule on the student's heads: p_no_driver >= 0.5 and the largest group (ties count)."""
    return p[6] >= 0.5 and p[6] >= max(float(np.sum(p[1:6])), p[0])


class FuseV:
    """The student + verifier half of FUSE_V on the moment timeline, and its OR with the app.

    moment(t, probs, frames), once per strip (t rises by 0.25 s):
    - hot = s >= s_low and not student_idle. A hot moment starts an episode (or continues it) and asks the verifier when no check
      of this episode has been made, or the last one is >= recheck_s old; a busy verifier means "try at the next moment". An
      episode ends when no moment has been hot for episode_gap_s; its cached answer goes with it.
    - raw = hot and the episode's latest p_yes >= v_min. Shown like the app's states: on once raw holds and the hot run has
      lasted min_hold (the run before the answer arrived counts, so the answer is shown as soon as it lands), off once raw has
      been false for min_hold.
    output(app_alert, app_name): the OR. The app wins the source and name; a FUSE_V-only alert is named by the student's argmax
    among the distraction heads."""

    def __init__(self, verifier, s_low=0.5, v_min=0.5, min_hold=0.5, recheck_s=4.0, episode_gap_s=1.0):
        self.v, self.s_low, self.v_min, self.min_hold = verifier, s_low, v_min, min_hold
        self.recheck_s, self.episode_gap_s = recheck_s, episode_gap_s
        self.t, self.s, self.probs = None, 0.0, None
        self.episode, self.n_episodes, self.last_hot, self.last_check, self.checks = None, 0, None, None, 0
        self.hot_since = self.off_since = None
        self.on = False

    def p_yes(self) -> float | None:
        return None if self.episode is None else self.v.result(self.episode)

    def moment(self, t: float, probs, frames: list | None) -> None:
        p = np.asarray(probs, np.float64)
        self.t, self.probs, self.s = t, p, share(p)
        hot = self.s >= self.s_low and not student_idle(p)
        if hot:
            if self.episode is None:
                self.n_episodes += 1
                self.episode, self.last_check = self.n_episodes, None
            self.last_hot = t
            self.hot_since = t if self.hot_since is None else self.hot_since
            due = self.last_check is None or t - self.last_check >= self.recheck_s - 1e-9
            if due and frames and all(f is not None for f in frames) and self.v.submit(self.episode, frames):
                self.last_check, self.checks = t, self.checks + 1
        else:
            self.hot_since = None
            if self.episode is not None and t - self.last_hot >= self.episode_gap_s - 1e-9:
                self.v.forget(self.episode)
                self.episode = None
        py = self.p_yes()
        raw = hot and py is not None and py >= self.v_min
        if raw:
            self.off_since = None
            if not self.on and t - self.hot_since >= self.min_hold - 1e-9:
                self.on = True
        elif self.on:
            self.off_since = t if self.off_since is None else self.off_since
            if t - self.off_since >= self.min_hold - 1e-9:
                self.on, self.off_since = False, None

    def output(self, app: bool, app_name: int) -> dict:
        if app:
            src, name = "app", int(app_name)
        elif self.on:
            src, name = "student+verifier", 1 + int(np.argmax(self.probs[1:6]))
        else:
            src, name = None, -1
        py = self.p_yes()
        return {"fusev_alert": src is not None, "source": src, "name": name, "s": round(float(self.s), 5),
                "p_yes": None if py is None else round(py, 5), "pending": self.episode is not None and self.v.pending(self.episode),
                "t_moment": None if self.t is None else round(self.t, 5)}


class FuseVRunner(StripRunner):
    """Per app frame: the strip buffer (tokens + verifier frames made once per grid tile), the student on each strip that
    completes, and the FuseV OR with the app's state of this frame. `t_moment` in the output is the latest moment the student
    has decided (about 1 s behind the frame)."""
    key = "fusev"

    def __init__(self, tokens, student, verifier, tones: list[str], crop: config.CropConfig, min_hold: float = 0.5,
                 view=verifier_view, w_of=None, **knobs):
        super().__init__(tokens, student, tones, w_of)
        self.crop, self.view = crop, view
        self.fv = FuseV(verifier, min_hold=min_hold, **{**KNOBS, **knobs})

    def extra(self, frame):
        return (self.view(frame, self.crop),)

    def step(self, frame, t: float, state: dict) -> dict:
        for strip, x, ok in self.strips(frame, t, state):
            frames = [None if strip.items[k] is None else strip.items[k][3] for k in VERIFIER_TILES]
            self.fv.moment(strip.t, self.student(x, ok), frames)
        return self.fv.output(app_alert(state, self.tones), state["shown"])

    def close(self):
        self.fv.v.close()


# ------------------------------------------------------------------------------------------------------------------ config
def fusev_config(meta: dict) -> dict | None:
    """The model JSON's optional `fusev` block (paths relative to the JSON):
        "fusev": {"student": "<name>.onnx", "verifier": "<dir>", "s_low": 0.5, "v_min": 0.5, "recheck_s": 4.0, "episode_gap_s": 1.0,
                  "face": {...as in fuse...}}
    None when absent (the feature is off)."""
    c = meta.get("fusev")
    if c is None:
        return None
    if not isinstance(c, dict) or not c.get("student") or not c.get("verifier"):
        raise ValueError(f"fusev needs 'student' and 'verifier' paths, not {c!r}")
    if bad := set(c) - {"student", "verifier", "face", *KNOBS}:
        raise ValueError(f"fusev: unknown keys {sorted(bad)}")
    out = {"student": str(c["student"]), "verifier": str(c["verifier"]), **{k: float(c.get(k, v)) for k, v in KNOBS.items()},
           "face": _face_files(c, "fusev")}
    if not (0 < out["s_low"] < 1 and 0 < out["v_min"] < 1 and out["recheck_s"] > 0 and out["episode_gap_s"] >= 0):
        raise ValueError(f"fusev: s_low and v_min must be in (0, 1), recheck_s > 0, episode_gap_s >= 0: {out}")
    return out


def from_model(model, smoothing: config.SmoothingConfig, live: bool = True) -> FuseVRunner:
    """The FUSE_V runner for a model whose JSON has `fusev` (ddd.fuse.runner_for checks the block and alert mode). live: the
    verifier runs in the background (the app); else inline (batch: reproducible)."""
    c, base = fusev_config(model.meta), Path(model.json_path).parent
    verifier = load_verifier(base / c["verifier"])
    tokens = AppTokenSource(model.crop, face_tokens(base, c["face"]))
    return FuseVRunner(tokens, OnnxStudent(base / c["student"]), AsyncVerifier(verifier, background=live), model.info["tones"],
                       model.crop, smoothing.min_hold, w_of=lambda: model.feats.get(W_NODE), **{k: c[k] for k in KNOBS})
