"""Settings that are shared by the server, the batch runner and the tools."""
from dataclasses import dataclass, asdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
WEB = Path(__file__).resolve().parent / "web"
DEFAULT_OUT = Path("G:/Claude/workspace/distracted-driver/scratch/detector/sessions")
DEFAULT_PORT = 4873

# ONNX Runtime execution providers, in order of preference. Add "DmlExecutionProvider" here later for DirectML.
PROVIDERS = ["CPUExecutionProvider"]
INTRA_OP_THREADS = 4
INTER_OP_THREADS = 1
OPENCV_THREADS = 2

JPEG_QUALITY = 85
JPEG_MAX_WIDTH = 1920
TIMELINE_SECONDS = 60.0
LOG_EVENTS = 6


@dataclass(frozen=True)
class SmoothingConfig:
    tau: float = 0.6            # seconds, time constant of the EMA over probabilities
    min_hold: float = 0.5       # seconds a new state must persist before it is shown
    unsure_below: float = 0.40  # top smoothed probability under this = "Not sure"

    def to_dict(self):
        return asdict(self)
