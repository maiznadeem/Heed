"""One frame in, one state out: infer -> smooth -> record. Shared by the live pipeline and the batch runner."""
from .config import SmoothingConfig
from .model import alert_threshold
from .record import FpsMeter, Recorder
from .smoothing import Smoother


def r5(x: float) -> float:
    return round(float(x), 5)


class Processor:
    def __init__(self, model, smoothing: SmoothingConfig, recorder: Recorder, fuse=None, still: bool = False):
        """fuse: an optional ddd.fuse runner (FUSE or FUSE_V, see ddd.fuse.runner_for); its output goes to state[fuse.key].
        None (the default) = the app alone, records unchanged. still: the source is one picture; a runner with photo() (FUSE)
        then scores it as one strip with only its middle tile instead of waiting for strips that never complete."""
        self.model, self.recorder, self.fuse, self.still = model, recorder, fuse, still
        th = alert_threshold(model.meta)
        self.smoother = Smoother(smoothing, model.info["tones"] if th is not None else None, th)
        self.fps = FpsMeter()
        self.i = 0

    def step(self, frame, t: float, src_frame: int) -> dict:
        raw, ms = self.model.infer(frame)
        s = self.smoother.update(t, raw)
        ev = s.event and {"t": r5(s.event["t"]), "class": s.event["class"], "conf": r5(s.event["conf"]), "p": r5(s.event["p"])}
        state = {
            "i": self.i, "t": r5(t), "src_frame": src_frame,
            "probs_raw": [r5(p) for p in raw], "probs": [r5(p) for p in s.probs],
            "top": s.top, "shown": s.shown, "shown_conf": r5(s.shown_conf), "since_t": r5(s.since_t),
            "fps": round(self.fps.tick(), 2), "infer_ms": round(ms, 3), "event": ev,
        }
        if self.smoother.alert_threshold is not None:   # alert mode only, so old records keep their shape
            state["p_distracted"] = None if s.p_distracted is None else round(s.p_distracted, 4)
        if self.fuse is not None:                        # FUSE / FUSE_V only, so other records keep their shape
            photo = self.still and getattr(self.fuse, "photo", None)
            state[self.fuse.key] = photo(frame, state) if photo else self.fuse.step(frame, t, state)
        self.i += 1
        self.recorder.frame(state)
        return state

    def close(self):
        if self.fuse is not None:
            self.fuse.close()
