"""The per-frame session record the film is cut from.

<out>/<YYYYMMDD-HHMMSS>-<source>[-2, -3, ... when that name is taken]/
  session.json   model JSON + onnx sha256, source (a still: + still_frames), smoothing and crop config, app commit, runtime, start/end,
                 alert_threshold (alert mode only), fuse / fusev (the model JSON's block, parsed, only when it has one)
  frames.jsonl   one line per processed frame (the same state the page receives; p_distracted in alert mode only,
                 fuse / fusev with FUSE / FUSE_V only); a still has still_frames lines, all src_frame 0, the last one decides
  events.json    every change of the shown state
  camera.mp4     camera sources only: the raw frames, frame k = src_frame k in frames.jsonl
"""
import json
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2

from . import config
from .fuse import fuse_config
from .fusev import fusev_config
from .model import alert_threshold
from .smoothing import still_frames


def app_commit() -> str:
    try:
        run = lambda *a: subprocess.run(["git", *a], cwd=config.REPO, capture_output=True, text=True, timeout=10)
        head = run("rev-parse", "HEAD")
        if head.returncode != 0:
            return "uncommitted"
        dirty = run("status", "--porcelain", "--", "ddd", "tools").stdout.strip()
        return head.stdout.strip() + ("+uncommitted" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return "uncommitted"


class Recorder:
    def __init__(self, out: Path, source, model, smoothing: config.SmoothingConfig, mode: str):
        start = datetime.now()
        n = 1
        while True:               # two runs in the same second: -2, -3, ... after the source name
            self.dir = Path(out) / f"{start:%Y%m%d-%H%M%S}-{source.slug}{f'-{n}' if n > 1 else ''}"
            try:
                self.dir.mkdir(parents=True, exist_ok=False)
                break
            except FileExistsError:
                n += 1
        self.session = {
            "mode": mode,
            "model": model.meta,
            "model_onnx": str(model.onnx_path),
            "model_sha256": model.sha256(),
            "source": source.info(),
            "smoothing": smoothing.to_dict(),
            "crop": model.crop.describe(source.width, source.height),
            "app_commit": app_commit(),
            "start": start.isoformat(timespec="milliseconds"),
            "runtime": model.runtime_info(),
            "opencv": cv2.__version__,
        }
        if getattr(source, "still", False):   # fed this many times at src_frame 0 (ddd.smoothing.still_frames); the last row decides
            self.session["source"]["still_frames"] = still_frames(smoothing, source.fps)
        if (th := alert_threshold(model.meta)) is not None:
            self.session["alert_threshold"] = th
        for key, parse in (("fuse", fuse_config), ("fusev", fusev_config)):
            if (c := parse(model.meta)) is not None:
                self.session[key] = c
        self._lock = threading.Lock()
        self._frames = open(self.dir / "frames.jsonl", "w", encoding="utf-8", newline="\n")
        self._n = 0
        self.events: list[dict] = []
        self.skipped: list[dict] = []
        self._video = None
        if source.kind == "camera":
            self._video = cv2.VideoWriter(str(self.dir / "camera.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                          source.fps, (source.width, source.height))
            self.session["camera_video"] = {"file": "camera.mp4", "codec": "mp4v", "nominal_fps": source.fps,
                                            "note": "frame k = src_frame k; real timing is t in frames.jsonl"}
        self._closed = False
        self._write_session()

    def _write_session(self):
        (self.dir / "session.json").write_text(json.dumps(self.session, indent=1), encoding="utf-8")

    def raw_frame(self, frame) -> None:
        if self._video is not None:
            self._video.write(frame)

    def frame(self, state: dict) -> None:
        with self._lock:
            if self._closed:
                return
            self._frames.write(json.dumps(state, separators=(",", ":")) + "\n")
            self._n += 1
            if self._n % 30 == 0:
                self._frames.flush()
            if state.get("event"):
                self.events.append(state["event"])
                (self.dir / "events.json").write_text(json.dumps(self.events, indent=1), encoding="utf-8")

    def pause_mark(self, status: str) -> None:
        """Pause/resume from the page. Paused time is not in the record: file sources continue at the next frame
        with t continuing from the last frame (no gap); camera sources record nothing while paused and t is wall time,
        so the gap shows. Either way every pause is listed here with the frame count at that moment."""
        with self._lock:
            self.session.setdefault("pauses", []).append(
                {"status": status, "after_frames": self._n, "wall": datetime.now().isoformat(timespec="milliseconds")})

    def skip(self, loop: int, src_frame: int, t: float) -> None:
        with self._lock:
            self.skipped.append({"loop": loop, "src_frame": src_frame, "t": round(t, 5)})

    def close(self, **extra) -> Path:
        with self._lock:
            if self._closed:
                return self.dir
            self._closed = True
            self._frames.close()
            if self._video is not None:
                self._video.release()
            (self.dir / "events.json").write_text(json.dumps(self.events, indent=1), encoding="utf-8")
            self.session.update(end=datetime.now().isoformat(timespec="milliseconds"), frames_processed=self._n,
                                frames_skipped=len(self.skipped), skipped=self.skipped, **extra)
            self._write_session()
        return self.dir


class FpsMeter:
    """Rolling processed-frames-per-second over the last `window` seconds of wall time."""
    def __init__(self, window: float = 1.0):
        self.window, self.stamps = window, []

    def tick(self, now: float | None = None) -> float:
        now = time.perf_counter() if now is None else now
        self.stamps.append(now)
        while self.stamps and now - self.stamps[0] > self.window:
            self.stamps.pop(0)
        if len(self.stamps) < 2:
            return 0.0
        return (len(self.stamps) - 1) / (self.stamps[-1] - self.stamps[0])
