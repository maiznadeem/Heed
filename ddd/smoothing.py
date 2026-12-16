"""Time-based smoothing of per-frame class probabilities. Pure: no I/O, no clocks.

- EMA over probabilities with alpha = 1 - exp(-dt / tau).
- The candidate state is the top smoothed class, or NOT_SURE (-1) when the top smoothed
  probability is under `unsure_below`.
- The shown state changes only after the same candidate has held continuously for `min_hold`
  seconds. Every change is one event {t, class, conf}.
- Before any candidate has held for `min_hold`, the shown state is NOT_SURE (no event for that).
- High-precision alert mode (the model JSON has `alert_threshold`): the candidate comes from `alert_state` over the
  smoothed probabilities instead of the top class. The hold times its group (distracted, ok, idle, not sure), so two
  distracted classes trading places still show as distracted; once a group is shown, its most probable class is shown
  and switches within the group after the new class has led for `name_hold` seconds (0 = at once; each switch is an
  event). The shown confidence is the share that set the
  state: the distracted share for a distracted state, 1 minus it for ok.
- A still (one picture) has no time axis, so the callers feed it `still_frames` times, at t = k / fps from 0: the state it
  holds from t = 0 is shown on the last of them, as the live app with --loop shows it once the hold has run.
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


def still_frames(cfg: SmoothingConfig, fps: float) -> int:
    """How many times a still is fed (t = k / fps from 0): up to the first frame past min_hold + name_hold, so a state held
    from t = 0 is shown on the last frame. 0.5 s + 0 s at 30 fps: 17 frames, the last at t = 0.533 s."""
    return math.floor((cfg.min_hold + cfg.name_hold) * fps + 1e-9) + 2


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
    shown_conf: float      # smoothed probability of the shown class (top smoothed probability when NOT_SURE);
                           # alert mode: the distracted share (distracted state) or 1 minus it (ok state)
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
    name: int | None = None                 # the class leading inside the shown group, and since when (name_hold)
    name_since: float | None = None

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
        key = self._key(cand)        # the hold times the class, or in alert mode its group
        if key != self.candidate:
            self.candidate, self.candidate_since = key, t

        if cand != self.name:
            self.name, self.name_since = cand, t

        event = None
        same_group = key == self._key(self.shown)
        if cand != self.shown and (t - self.name_since >= self.cfg.name_hold - 1e-9 if same_group
                                   else t - self.candidate_since >= self.cfg.min_hold - 1e-9):
            self.shown, self.since_t = cand, t
            # "conf" is what set the state; "p" is the shown class's own probability, the number the page prints
            event = {"t": t, "class": cand, "conf": self._conf(top, p_dis),
                     "p": float(self.probs[top] if cand == NOT_SURE else self.probs[cand])}
        return SmoothResult(self.probs.copy(), top, self.shown, self._conf(top, p_dis), self.since_t, event, p_dis)

    def _key(self, k: int):
        """Alert mode: the group a state belongs to ("dis", "ok", "idle" or NOT_SURE); once a group is shown, its most
        probable class is shown and may change within the group without a new hold. Otherwise the class itself."""
        if self.alert_threshold is None or k == NOT_SURE:
            return k
        return "dis" if self.tones[k] in DISTRACTED else self.tones[k]

    def _conf(self, top: int, p_dis: float | None) -> float:
        """Alert mode: the share that set the state (p_dis for distracted, 1 - p_dis for ok). Else the class's probability."""
        key = self._key(self.shown)
        if p_dis is not None and key in ("dis", "ok"):
            return float(p_dis if key == "dis" else 1 - p_dis)
        return float(self.probs[top] if self.shown == NOT_SURE else self.probs[self.shown])
