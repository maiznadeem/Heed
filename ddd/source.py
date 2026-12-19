"""Opening a camera index, a video file or a still image with OpenCV."""
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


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
    cap: "cv2.VideoCapture | StillCapture"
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


def read_image(p) -> np.ndarray | None:
    """A still image file -> BGR uint8, as the training store and the scoreboard read photos: a 16-bit .tif through the 1-99
    percentile stretch, else cv2.imdecode(file bytes, IMREAD_COLOR). None when the file is missing or does not decode."""
    if not Path(p).exists():
        return None
    if str(p).lower().endswith((".tif", ".tiff")):
        from PIL import Image
        im = Image.open(p)
        if im.mode in ("I;16", "I;16B", "I", "F"):
            a = np.asarray(im, dtype=np.float32)
            lo, hi = np.percentile(a, (1, 99))
            im = Image.fromarray(np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8))
        return cv2.cvtColor(np.asarray(im.convert("RGB")), cv2.COLOR_RGB2BGR)
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)


class StillCapture:
    """The cv2.VideoCapture calls the app makes, for one image decoded by read_image: one frame per pass, rewound by
    set(CAP_PROP_POS_FRAMES, 0). OpenCV's own capture decodes JPEG through FFmpeg (a few levels off cv2.imdecode) and can walk a
    numbered file's siblings as an image sequence; this reads exactly the photo, the way the model's training and scoring did."""
    def __init__(self, frame: np.ndarray):
        self.frame, self.pos = frame, 0

    def isOpened(self) -> bool:
        return self.frame is not None

    def grab(self) -> bool:
        ok = self.frame is not None and self.pos == 0
        self.pos += ok
        return ok

    def retrieve(self):
        return (True, self.frame.copy()) if self.frame is not None and self.pos == 1 else (False, None)

    def read(self):
        return self.retrieve() if self.grab() else (False, None)

    def set(self, prop, value) -> bool:
        if prop == cv2.CAP_PROP_POS_FRAMES:
            self.pos = int(value)
            return True
        return False

    def get(self, prop) -> float:
        h, w = self.frame.shape[:2]
        return {cv2.CAP_PROP_FRAME_WIDTH: w, cv2.CAP_PROP_FRAME_HEIGHT: h, cv2.CAP_PROP_FRAME_COUNT: 1,
                cv2.CAP_PROP_POS_FRAMES: self.pos}.get(prop, 0.0)        # fps 0 = unknown: open_source uses 30

    def getBackendName(self) -> str:
        return "read_image"

    def release(self) -> None:
        self.frame = None


def open_source(arg: str) -> Source:
    arg = str(arg)
    if re.fullmatch(r"\d+", arg):
        cap = cv2.VideoCapture(int(arg))
        if not cap.isOpened():
            raise RuntimeError(f"cannot open camera {arg}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        kind, spec, name, slug, count = "camera", arg, f"Camera {arg}", f"camera{arg}", None
        still = False
    else:
        p = Path(arg).resolve()
        if not p.exists():
            raise FileNotFoundError(p)
        frame = read_image(p) if cv2.haveImageReader(str(p)) else None
        cap = StillCapture(frame) if frame is not None else cv2.VideoCapture(str(p))
        if not cap.isOpened():
            raise RuntimeError(f"cannot open video {p}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
        kind, spec, name, slug = "file", str(p), p.name, re.sub(r"[^A-Za-z0-9._-]+", "_", p.stem)
        still = frame is not None or count == 1
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    return Source(kind, spec, name, slug, float(fps), w, h, count, cap, still)
