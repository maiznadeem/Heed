"""Opening a camera index or a video file with OpenCV."""
import re
from dataclasses import dataclass
from pathlib import Path

import cv2


@dataclass
class Source:
    kind: str              # "camera" or "file"
    spec: str              # camera index or absolute file path
    name: str              # shown in the status pill: "Camera 0" or the file name
    slug: str              # used in the session folder name
    fps: float
    width: int
    height: int
    frame_count: int | None
    cap: cv2.VideoCapture
    still: bool = False    # one picture: an image file (OpenCV's frame count is unreliable for JPEG) or a one-frame file

    def info(self) -> dict:
        d = {"kind": self.kind, "name": self.name, "fps": self.fps, "width": self.width,
             "height": self.height, "frame_count": self.frame_count}
        d["camera_index" if self.kind == "camera" else "path"] = int(self.spec) if self.kind == "camera" else self.spec
        return d

    def rewind(self) -> None:
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    def release(self) -> None:
        self.cap.release()


def open_source(arg: str) -> Source:
    arg = str(arg)
    if re.fullmatch(r"\d+", arg):
        cap = cv2.VideoCapture(int(arg))
        if not cap.isOpened():
            raise RuntimeError(f"cannot open camera {arg}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        kind, spec, name, slug, count = "camera", arg, f"Camera {arg}", f"camera{arg}", None
    else:
        p = Path(arg).resolve()
        if not p.exists():
            raise FileNotFoundError(p)
        cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            raise RuntimeError(f"cannot open video {p}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
        kind, spec, name, slug = "file", str(p), p.name, re.sub(r"[^A-Za-z0-9._-]+", "_", p.stem)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    still = kind == "file" and (count == 1 or cv2.haveImageReader(spec))
    return Source(kind, spec, name, slug, float(fps), w, h, count, cap, still)
