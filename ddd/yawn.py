"""YAWN cue (CARD-PROVEN 2b): jawOpen > 0.5 held >= 1.0 s, from MediaPipe Face Landmarker blendshapes on the full frame.

Off unless the model JSON's fuse block has a "yawn" entry; ddd.fuse ORs it into FUSE's "now" alert. It is the measured rule,
step for step as the card's extractor and rule engine computed it (extract_signals.py, proven_rules.py):
- Samples on the ABSOLUTE 100 ms grid. Grid time g ms takes the frame nearest to it:
  - with the source's fps (a file, frame n at t = n / fps): frame n = int(round(g / 1000 * fps)), the extractor's own
    expression (Python round: ties go to the even frame);
  - without fps (a camera): the nearest frame by time, ddd.fuse.StripBuffer's rule on a 0.1 s step.
  A grid time whose frame never arrives (a skipped frame) has no sample.
- Face Landmarker in VIDEO mode, timestamp = g, num_faces 2, blendshapes and transformation matrixes on, MediaPipe's default
  confidences, on the RGB of the full BGR frame. Driver = the face with the largest landmark bounding box in pixels (the first
  one on a tie). jawOpen = its blendshape; no face, no value.
- jawOpen is read at 4 decimals, the precision of the signal CSVs the rule was measured on: a yawning sample is
  round(jawOpen, 4) > jaw_open.
- run = the consecutive yawning samples ending at the latest one; any other sample (no face, jaw closed) and any missing grid
  time end it. alert = run >= hold (1.0 s = 10 samples).
- The state at t is the sample at the last grid time <= t (t in whole ms, int(round(t x 1000)), as the rule engine reads unit
  times); when that grid time has no sample, the state is "no alert", as a missing sample is in the rule engine."""
import math
from collections import deque
from pathlib import Path
from typing import Callable

STEP_MS = 100
JAW_DECIMALS = 4
OFF = {"jaw_open": None, "run_s": 0.0, "alert": False}


def frame_index(t_ms: int, fps: float) -> int:
    """The extractor's frame for grid time t_ms (extract_signals.frame_index)."""
    return int(round(t_ms / 1000.0 * fps))


def hold_samples(hold_s: float) -> int:
    n = round(hold_s * 1000 / STEP_MS)
    if n < 1 or abs(n * STEP_MS - hold_s * 1000) > 1e-6:
        raise ValueError(f"yawn hold_s must be a positive multiple of {STEP_MS / 1000} s, not {hold_s!r}")
    return n


class JawTimer:
    """Grid samples (index g = t_ms // 100, rising) -> (run, alert). A gap in g ends the run, like a missing sample."""

    def __init__(self, jaw_open: float = 0.5, hold: int = 10):
        self.jaw_open, self.hold = jaw_open, hold
        self.g = None
        self.run = 0

    def update(self, g: int, jaw: float | None) -> tuple[int, bool]:
        if self.g is not None and g != self.g + 1:
            self.run = 0
        self.g = g
        yawning = jaw is not None and round(float(jaw), JAW_DECIMALS) > self.jaw_open
        self.run = self.run + 1 if yawning else 0
        return self.run, self.run >= self.hold


class GridSampler:
    """(t, frame), t rising -> [(g, frame)]: the grid samples this frame gives (g = grid index, time g x 100 ms; usually 0 or 1)."""

    def __init__(self, fps: float | None = None, start_ms: int = 0):
        self.fps, self.first = fps, -(-int(start_ms) // STEP_MS)
        self.next = self.first                         # the lowest grid index not yet given
        self.open = None                               # camera: (g, distance, frame), the nearest frame so far of slot g
        self.last_t = None

    def push(self, t: float, frame) -> list:
        if self.last_t is not None and t <= self.last_t:
            return []
        self.last_t = t
        return self._by_index(t, frame) if self.fps else self._nearest(t, frame)

    def _by_index(self, t, frame):
        n, f = round(t * self.fps), self.fps
        lo = max(self.next, math.floor((n - 0.5) / f * 1000 / STEP_MS) - 1)
        hi = math.ceil((n + 0.5) / f * 1000 / STEP_MS) + 1
        out = [(g, frame) for g in range(lo, hi + 1) if frame_index(g * STEP_MS, f) == n]
        if out:
            self.next = out[-1][0] + 1
        return out

    def _nearest(self, t, frame):
        step = STEP_MS / 1000
        g, out = math.floor(t / step + 0.5), []
        d = abs(t - g * step)
        if g >= self.next and (self.open is None or self.open[0] != g or d < self.open[1]):
            if self.open is not None and self.open[0] < g:
                out.append((self.open[0], self.open[2]))
            self.open = (g, d, frame)
        if self.open is not None and self.open[0] <= math.floor(t / step + 1e-9):
            out.append((self.open[0], self.open[2]))
            self.open = None
        out = [s for s in out if s[0] >= self.next]
        if out:
            self.next = out[-1][0] + 1
        return out


class MPJaw:
    """frame (BGR) + grid time (ms) -> the driver's jawOpen, or None without a face. The extractor's landmarker options."""

    def __init__(self, task_path: str | Path):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self.mp = mp
        o = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(task_path)), num_faces=2,
                                         running_mode=vision.RunningMode.VIDEO, output_face_blendshapes=True,
                                         output_facial_transformation_matrixes=True)
        self.lm = vision.FaceLandmarker.create_from_options(o)

    def __call__(self, bgr, t_ms: int) -> float | None:
        import cv2
        h, w = bgr.shape[:2]
        return driver_jaw(self.lm.detect_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                                                                 data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), int(t_ms)), w, h)

    def close(self):
        self.lm.close()


def driver_jaw(res, w: int, h: int) -> float | None:
    """FaceLandmarkerResult -> jawOpen of the face with the largest landmark box in pixels (extract_signals.face_fields)."""
    faces = list(res.face_landmarks or [])
    if not faces:
        return None
    areas = []
    for lm in faces:
        xs, ys = [p.x * w for p in lm], [p.y * h for p in lm]
        areas.append((max(xs) - min(xs)) * (max(ys) - min(ys)))
    i = max(range(len(faces)), key=lambda k: (areas[k], -k))
    bl = res.face_blendshapes or []
    if i < len(bl):
        for c in bl[i]:
            if c.category_name == "jawOpen":
                return float(c.score)
    return None


class YawnCue:
    """Per app frame: step(frame, t) -> {"jaw_open", "run_s", "alert"}, the cue's state at t (see the module docstring).
    jaw(frame, t_ms) -> jawOpen or None (MPJaw, or a fake in tests); name = the app's class index of "yawn".
    log: an optional list that gets (t_ms, jaw, run, alert) for every grid sample (parity runs)."""

    def __init__(self, jaw: Callable, fps: float | None = None, jaw_open: float = 0.5, hold_s: float = 1.0, name: int = -1,
                 start_ms: int = 0, log: list | None = None):
        self.jaw, self.name, self.log = jaw, name, log
        self.grid = GridSampler(fps, start_ms)
        self.timer = JawTimer(jaw_open, hold_samples(hold_s))
        self.ahead: deque = deque()                    # samples whose grid time is still after the frame's t
        self.now = None                                # (g, state) of the last sample at or before t

    def step(self, frame, t: float) -> dict:
        for g, f in self.grid.push(t, frame):
            jaw = self.jaw(f, g * STEP_MS)
            run, alert = self.timer.update(g, jaw)
            st = {"jaw_open": None if jaw is None else round(float(jaw), JAW_DECIMALS), "run_s": round(run * STEP_MS / 1000, 1),
                  "alert": bool(alert)}
            self.ahead.append((g, st))
            if self.log is not None:
                self.log.append((g * STEP_MS, jaw, run, bool(alert)))
        g_now = int(round(t * 1000)) // STEP_MS          # t in whole ms, as the extractor and rule engine read unit times
        while self.ahead and self.ahead[0][0] <= g_now:
            self.now = self.ahead.popleft()
        return dict(self.now[1]) if self.now is not None and self.now[0] == g_now else dict(OFF)

    def close(self):
        if hasattr(self.jaw, "close"):
            self.jaw.close()
