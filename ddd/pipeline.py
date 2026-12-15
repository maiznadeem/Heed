"""The live pipeline thread: read frame -> preprocess -> infer -> smooth -> record -> publish (state + JPEG).

A still (one picture) plays as --loop plays it, for ddd.smoothing.still_frames frames even without --loop, and none of them is
skipped when inference lags: the smoother's hold runs and the last frame shows the app's decision."""
import logging
import threading
import time

import cv2

from . import config
from .fuse import runner_for
from .core import Processor
from .smoothing import still_frames

log = logging.getLogger("ddd")


def encode_jpeg(frame, quality: int = config.JPEG_QUALITY, max_width: int = config.JPEG_MAX_WIDTH) -> bytes:
    h, w = frame.shape[:2]
    if w > max_width:
        frame = cv2.resize(frame, (max_width, round(h * max_width / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


class Pipeline(threading.Thread):
    def __init__(self, source, model, smoothing, recorder, publish, on_status, loop_file=False):
        super().__init__(name="ddd-pipeline", daemon=True)
        self.src, self.recorder, self.publish, self.on_status, self.loop_file = source, recorder, publish, on_status, loop_file
        fps = source.fps if source.kind == "file" else None      # a file's frame n is at n / fps (the YAWN cue's grid)
        self.proc = Processor(model, smoothing, recorder, runner_for(model, smoothing, fps=fps), still=source.still)
        self.hold = still_frames(smoothing, source.fps) if source.still else 0   # a still replays until its hold has run
        self._stop = threading.Event()
        self._resume = threading.Event()
        self._resume.set()
        self.status = "running"   # running | paused | ended | error
        self.error = None

    # control, from any thread
    def stop(self):
        self._stop.set()
        self._resume.set()

    def toggle_pause(self) -> bool:
        if self.status in ("ended", "error"):
            return False
        if self._resume.is_set():
            self._resume.clear(); self._set_status("paused")
        else:
            self._resume.set(); self._set_status("running")
        self.recorder.pause_mark(self.status)
        return self.status == "paused"

    def _set_status(self, s):
        self.status = s
        self.on_status(s)

    def run(self):
        try:
            (self._run_camera if self.src.kind == "camera" else self._run_file)()
            if not self._stop.is_set():
                self._set_status("ended")
        except Exception as e:  # keep the server up, say what happened
            log.exception("pipeline failed")
            self.error = repr(e)
            self._set_status("error")
        finally:
            if self._stop.is_set() and self.status in ("running", "paused"):
                self.status = "stopped"
            self.proc.close()
            self.src.release()
            self.recorder.close(final_status=self.status, error=self.error)

    def _emit(self, frame, t, src_frame):
        state = self.proc.step(frame, t, src_frame)
        self.publish(state, encode_jpeg(frame))

    def _paused_wait(self) -> bool:
        """Blocks while paused. Returns True if it waited (callers reset their pacing)."""
        if self._resume.is_set():
            return False
        self._resume.wait()
        return True

    def _run_file(self):
        cap, fps = self.src.cap, self.src.fps
        period = 1.0 / fps
        consumed, src_frame, loop_n = 0, 0, 0      # consumed counts every source frame across loops
        base, base_k = time.perf_counter(), 0
        while not self._stop.is_set():
            if self._paused_wait():
                base, base_k = time.perf_counter(), consumed
                continue
            target = base + (consumed - base_k) * period
            lag = time.perf_counter() - target
            if lag < 0 and self._stop.wait(-lag):
                break
            if lag > period and not self.src.still:   # inference could not keep up: skip this frame and say so in the record
                ok, frame = cap.grab(), None
                if ok:
                    self.recorder.skip(loop_n, src_frame, consumed / fps)
                    consumed += 1; src_frame += 1
                    continue
            else:
                ok, frame = cap.read()
            if not ok:
                if (self.loop_file or consumed < self.hold) and src_frame > 0:
                    self.src.rewind(); loop_n += 1; src_frame = 0
                    continue
                break
            self._emit(frame, consumed / fps, src_frame)
            consumed += 1; src_frame += 1

    def _run_camera(self):
        cap, t0, k, fails = self.src.cap, time.perf_counter(), 0, 0
        while not self._stop.is_set():
            ok, frame = cap.read()
            t = time.perf_counter() - t0
            if not ok:
                fails += 1
                if fails > 100:
                    raise RuntimeError("camera stopped delivering frames")
                time.sleep(0.01)
                continue
            fails = 0
            if not self._resume.is_set():
                continue     # paused: keep draining the camera, record nothing
            self.recorder.raw_frame(frame)
            self._emit(frame, t, k)
            k += 1
