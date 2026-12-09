"""Settings that are shared by the server, the batch runner and the tools."""
import os
from dataclasses import dataclass, asdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
WEB = Path(__file__).resolve().parent / "web"
# Sessions go to ./sessions in the repo unless DDD_OUT names another folder (or --out is given).
DEFAULT_OUT = Path(os.environ.get("DDD_OUT") or REPO / "sessions")
DEFAULT_PORT = 4873

# ONNX Runtime execution providers, in order of preference.
# Graphics card first when the installed onnxruntime has DirectML (pip install onnxruntime-directml), else the CPU.
# DDD_PROVIDER=cpu (any case) forces the CPU. Measured on an RX 6700 XT: 10 ms a frame against 78 ms on four CPU threads.
PREFERRED = (["CPUExecutionProvider"] if os.environ.get("DDD_PROVIDER", "").strip().lower() == "cpu"
             else ["DmlExecutionProvider", "CPUExecutionProvider"])


def providers():
    import onnxruntime as ort
    return [p for p in PREFERRED if p in ort.get_available_providers()]
INTRA_OP_THREADS = 4
INTER_OP_THREADS = 1
OPENCV_THREADS = 2

JPEG_QUALITY = 85
JPEG_MAX_WIDTH = 1920
TIMELINE_SECONDS = 60.0
LOG_EVENTS = 6


@dataclass(frozen=True)
class CropConfig:
    """Crop the frame to the training aspect (4:3, full height) before the squash; `x` places the crop
    horizontally (0 = left edge, 0.5 = centre, 1 = right edge). mode "none" squashes the full frame."""
    mode: str = "4:3"           # "4:3" | "none"
    x: float = 0.5

    def __post_init__(self):
        if self.mode not in ("4:3", "none"):
            raise ValueError(f"crop mode must be '4:3' or 'none', not {self.mode!r}")
        if not 0.0 <= self.x <= 1.0:
            raise ValueError(f"crop x must be in 0..1, not {self.x}")

    def rect(self, width: int, height: int) -> tuple[int, int, int, int]:
        """-> (x, y, w, h) in source pixels. Frames already 4:3 or narrower are not cropped."""
        if self.mode == "none" or width * 3 <= height * 4:
            return 0, 0, width, height
        w = round(height * 4 / 3)
        return round((width - w) * self.x), 0, w, height

    def describe(self, width: int, height: int) -> dict:
        x, y, w, h = self.rect(width, height)
        return {"mode": self.mode, "crop_x": self.x, "rect": [x, y, w, h], "source_size": [width, height],
                "cropped": (w, h) != (width, height)}


@dataclass(frozen=True)
class SmoothingConfig:
    tau: float = 0.6            # seconds, time constant of the EMA over probabilities
    min_hold: float = 0.5       # seconds a new state must persist before it is shown
    unsure_below: float = 0.40  # top smoothed probability under this = "Not sure"
    name_hold: float = 0.0      # alert mode: seconds another class of the shown group must lead before the name changes

    def to_dict(self):
        return asdict(self)


def add_crop_args(ap) -> None:
    ap.add_argument("--crop", choices=["4:3", "none"], default="4:3",
                    help="crop the frame to 4:3 (full height) before the squash, or 'none' for the full frame")
    ap.add_argument("--crop-x", type=float, default=0.5, help="horizontal crop position, 0 = left, 0.5 = centre, 1 = right")


def crop_from_args(a) -> CropConfig:
    return CropConfig(mode=a.crop, x=a.crop_x)
