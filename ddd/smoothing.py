"""Time-based smoothing of per-frame class probabilities. Pure: no I/O, no clocks.

- EMA over probabilities with alpha = 1 - exp(-dt / tau).
- The candidate state is the top smoothed class, or NOT_SURE (-1) when the top smoothed
  probability is under `unsure_below`.
- The shown state changes only after the same candidate has held continuously for `min_hold`
  seconds. Every change is one event {t, class, conf}.
- Before any candidate has held for `min_hold`, the shown state is NOT_SURE (no event for that).
"""
import math
from dataclasses import dataclass, field

import numpy as np

from .config import SmoothingConfig

NOT_SURE = -1


def ema_alpha(dt: float, tau: float) -> float:
    if dt <= 0:
        return 0.0
    if tau <= 0:
        return 1.0
    return 1.0 - math.exp(-dt / tau)


@dataclass
class SmoothResult:
    probs: np.ndarray      # smoothed probabilities
    top: int               # argmax of the smoothed probabilities
    shown: int             # class index, or NOT_SURE
    shown_conf: float      # smoothed probability of the shown class (top smoothed probability when NOT_SURE)
    since_t: float         # time the shown state began
    event: dict | None     # {"t", "class", "conf"} when the shown state changed on this frame


@dataclass
class Smoother:
    cfg: SmoothingConfig = field(default_factory=SmoothingConfig)
    probs: np.ndarray | None = None
    last_t: float | None = None
    shown: int = NOT_SURE
    since_t: float | None = None
    candidate: int | None = None
    candidate_since: float | None = None

    def update(self, t: float, raw: np.ndarray) -> SmoothResult:
        raw = np.asarray(raw, dtype=np.float64)
        if self.probs is None:
            self.probs = raw.copy()
            self.since_t = t
        else:
            a = ema_alpha(t - self.last_t, self.cfg.tau)
            self.probs = self.probs + a * (raw - self.probs)
        self.last_t = t

        top = int(np.argmax(self.probs))
        cand = top if self.probs[top] >= self.cfg.unsure_below else NOT_SURE
        if cand != self.candidate:
            self.candidate, self.candidate_since = cand, t

        event = None
        if cand != self.shown and t - self.candidate_since >= self.cfg.min_hold - 1e-9:
            self.shown, self.since_t = cand, t
            event = {"t": t, "class": cand, "conf": self._conf(top)}
        return SmoothResult(self.probs.copy(), top, self.shown, self._conf(top), self.since_t, event)

    def _conf(self, top: int) -> float:
        return float(self.probs[top] if self.shown == NOT_SURE else self.probs[self.shown])
