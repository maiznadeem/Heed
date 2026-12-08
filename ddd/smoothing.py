"""Time-based smoothing of per-frame class probabilities. Pure: no I/O, no clocks.

- EMA over probabilities with alpha = 1 - exp(-dt / tau).
- The candidate state is the top smoothed class, or NOT_SURE (-1) when the top smoothed
  probability is under `unsure_below`.
- The shown state changes only after the same candidate has held continuously for `min_hold`
  seconds. Every change is one event {t, class, conf}.
- Before any candidate has held for `min_hold`, the shown state is NOT_SURE (no event for that).
- High-precision alert mode (the model JSON has `alert_threshold`): the candidate comes from `alert_state` over the
  smoothed probabilities instead of the top class; the hold is the same.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from .config import SmoothingConfig

NOT_SURE = -1
DISTRACTED = ("phone", "warn")


def _groups(probs, tones) -> dict:
    """tone group -> (summed probability, class indices) for "dis" (phone/warn), "ok" and "idle"."""
    out = {}
    for g, ts in (("dis", DISTRACTED), ("ok", ("ok",)), ("idle", ("idle",))):
        ks = [k for k, t in enumerate(tones) if t in ts]
        out[g] = (float(sum(probs[k] for k in ks)), ks)
    return out


def distracted_share(probs, tones) -> float | None:
    """p_dis / (p_dis + p_ok): the distracted share of the attentive-or-distracted probability (None when both are 0)."""
    g = _groups(probs, tones)
    den = g["dis"][0] + g["ok"][0]
    return g["dis"][0] / den if den > 0 else None


def alert_state(probs, tones: list[str], threshold: float) -> int:
    """The high-precision alert rule: smoothed probabilities -> class index to show, or NOT_SURE.

    p_dis, p_ok, p_idle = summed probabilities of the classes with tone phone/warn, ok, idle.
    - p_idle is the largest group (ties count) and >= 0.5   -> the most probable idle class
    - p_dis / (p_dis + p_ok) >= threshold                  -> the most probable distracted class
    - p_ok / (p_dis + p_ok) >= threshold                   -> the most probable ok class
    - otherwise                                            -> NOT_SURE
    """
    g = _groups(probs, tones)
    (p_dis, dis), (p_ok, ok), (p_idle, idle) = g["dis"], g["ok"], g["idle"]
    top = lambda ks: max(ks, key=lambda k: probs[k])
    if idle and p_idle >= 0.5 and p_idle >= max(p_dis, p_ok):
        return top(idle)
    den = p_dis + p_ok
    if den > 0 and dis and p_dis / den >= threshold:
        return top(dis)
    if den > 0 and ok and p_ok / den >= threshold:
        return top(ok)
    return NOT_SURE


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
    p_distracted: float | None = None   # alert mode only: distracted_share of the smoothed probabilities


@dataclass
class Smoother:
    cfg: SmoothingConfig = field(default_factory=SmoothingConfig)
    tones: list[str] | None = None          # class tones (model.class_info); needed only in alert mode
    alert_threshold: float | None = None    # None = today's rule (top class, unsure_below)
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
        if self.alert_threshold is None:
            cand, p_dis = (top if self.probs[top] >= self.cfg.unsure_below else NOT_SURE), None
        else:
            cand = alert_state(self.probs, self.tones, self.alert_threshold)
            p_dis = distracted_share(self.probs, self.tones)
        if cand != self.candidate:
            self.candidate, self.candidate_since = cand, t

        event = None
        if cand != self.shown and t - self.candidate_since >= self.cfg.min_hold - 1e-9:
            self.shown, self.since_t = cand, t
            event = {"t": t, "class": cand, "conf": self._conf(top)}
        return SmoothResult(self.probs.copy(), top, self.shown, self._conf(top), self.since_t, event, p_dis)

    def _conf(self, top: int) -> float:
        return float(self.probs[top] if self.shown == NOT_SURE else self.probs[self.shown])
