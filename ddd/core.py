"""One frame in, one state out: infer -> smooth -> record. Shared by the live pipeline and the batch runner."""
from .config import SmoothingConfig
from .record import FpsMeter, Recorder
from .smoothing import Smoother


def r5(x: float) -> float:
    return round(float(x), 5)


class Processor:
    def __init__(self, model, smoothing: SmoothingConfig, recorder: Recorder):
        self.model, self.recorder = model, recorder
        self.smoother = Smoother(smoothing)
        self.fps = FpsMeter()
        self.i = 0

    def step(self, frame, t: float, src_frame: int) -> dict:
        raw, ms = self.model.infer(frame)
        s = self.smoother.update(t, raw)
        ev = s.event and {"t": r5(s.event["t"]), "class": s.event["class"], "conf": r5(s.event["conf"])}
        state = {
            "i": self.i, "t": r5(t), "src_frame": src_frame,
            "probs_raw": [r5(p) for p in raw], "probs": [r5(p) for p in s.probs],
            "top": s.top, "shown": s.shown, "shown_conf": r5(s.shown_conf), "since_t": r5(s.since_t),
            "fps": round(self.fps.tick(), 2), "infer_ms": round(ms, 3), "event": ev,
        }
        self.i += 1
        self.recorder.frame(state)
        return state
