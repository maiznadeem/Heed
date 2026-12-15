"""python -m ddd.batch --source <video> --model models/<name> [--out DIR] [--crop 4:3|none] [--crop-x 0..1]

No server, no real-time pacing: every frame of the file, as fast as the thread caps allow.
Timestamps are frame index / source fps. Writes the same session folder as the live app.
A still (one picture) is fed ddd.smoothing.still_frames times (src_frame 0 each time, as --loop replays it), so the
smoother's hold runs and the last row carries the app's decision.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2

from . import config
from .fuse import runner_for
from .core import Processor
from .model import Model
from .record import Recorder
from .smoothing import still_frames
from .source import open_source


def run(source_arg: str, model_arg: str, out: Path, smoothing=config.SmoothingConfig(), progress=True,
        crop: config.CropConfig | None = None) -> Path:
    cv2.setNumThreads(config.OPENCV_THREADS)
    src = open_source(source_arg)
    if src.kind != "file":
        raise SystemExit("batch mode needs a video file")
    model = Model(model_arg, crop)
    rec = Recorder(out, src, model, smoothing, mode="batch")
    proc = Processor(model, smoothing, rec, runner_for(model, smoothing, live=False, fps=src.fps), still=src.still)
    hold = still_frames(smoothing, src.fps) if src.still else 0
    t0, n, k, infer_total = time.perf_counter(), 0, 0, 0.0      # k: frame within the pass (a still replays from 0)
    try:
        while True:
            ok, frame = src.cap.read()
            if not ok and k and n < hold:
                src.rewind()
                k = 0
                continue
            if not ok:
                break
            state = proc.step(frame, n / src.fps, k)
            infer_total += state["infer_ms"]
            n += 1
            k += 1
            if progress and n % 300 == 0:
                print(f"  {n} frames", file=sys.stderr)
    finally:
        proc.close()
        src.release()
        wall = time.perf_counter() - t0
        folder = rec.close(frames_read=n, wall_seconds=round(wall, 3),
                           mean_processing_fps=round(n / wall, 2) if wall else None,
                           mean_infer_ms=round(infer_total / (1 if src.still else n), 3) if n else None)   # a still infers once
    return folder


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ddd.batch", description=__doc__.splitlines()[0])
    ap.add_argument("--source", required=True, help="video file")
    ap.add_argument("--model", required=True, help="models/<name> (pair of .onnx + .json)")
    ap.add_argument("--out", type=Path, default=config.DEFAULT_OUT)
    config.add_crop_args(ap)
    a = ap.parse_args(argv)
    folder = run(a.source, a.model, a.out, crop=config.crop_from_args(a))
    print(folder)


if __name__ == "__main__":
    main()
