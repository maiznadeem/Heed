"""The app's yawn timer against the rule engine the card's numbers came from (CARD-PROVEN's proven_rules.py, imported by path).

Needs pandas and proven_rules.py (HEED_PROVEN_RULES, default: heed-face's scratch copy); skipped where either is missing."""
import csv
import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

from ddd.yawn import YawnCue

RULES = Path(os.environ.get("HEED_PROVEN_RULES", "C:/Work/Claude/workspace/distracted-driver/scratch/heed-face/proven/score/"
                                                 "proven_rules.py"))
COLS = ["t_ms", "face", "n_faces", "yaw", "pitch", "roll", "look_down_l", "look_down_r", "look_up_l", "look_up_r", "look_in_l",
        "look_in_r", "look_out_l", "look_out_r", "blink_l", "blink_r", "jaw_open", "ear", "mar"]


def proven_rules():
    pytest.importorskip("pandas")
    if not RULES.is_file():
        pytest.skip(f"proven_rules.py not here ({RULES}; HEED_PROVEN_RULES)")
    spec = importlib.util.spec_from_file_location("proven_rules", RULES)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def synthetic_jaw(seed, n):
    """{grid index: jawOpen (6 decimals) or None (no face)}; grid indices left out are missing samples (no row)."""
    rng = np.random.default_rng(seed)
    jaw, g = {}, 0
    while g < n:
        kind, k = rng.integers(0, 5), int(rng.integers(1, 25))
        for i in range(g, min(n, g + k)):
            if kind == 0:
                jaw[i] = round(float(rng.uniform(0.0, 0.45)), 6)              # closed
            elif kind == 1:
                jaw[i] = round(float(rng.uniform(0.55, 1.0)), 6)              # open
            elif kind == 2:
                jaw[i] = round(float(0.5 + rng.integers(-15, 16) * 1e-5), 6)  # at the threshold, around the 4th decimal
            elif kind == 3:
                jaw[i] = None if rng.random() < 0.7 else round(float(rng.uniform(0.55, 1.0)), 6)   # no face, mostly
            # kind 4: missing samples (no row, like the gaps between extracted windows)
        g += k
    return jaw


def write_face_csv(path, jaw):
    """The extractor's face CSV layout: values at 4 decimals; no face -> face 0, the rest empty."""
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLS)
        for g in sorted(jaw):
            j = jaw[g]
            if j is None:
                w.writerow([g * 100, 0, 0] + [""] * (len(COLS) - 3))
            else:
                w.writerow([g * 100, 1, 1, "0.0000", "0.0000", "0.0000"] + ["0.1000"] * 10 + [f"{j:.4f}", "0.3000", "0.1000"])


@pytest.mark.parametrize("seed,fps", [(0, 30.0), (1, 15.0), (2, 29.97), (3, 10.0)])
def test_yawn_alert_times_equal_proven_rules(tmp_path, seed, fps):
    PR = proven_rules()
    import pandas as pd
    n = 3000                                                              # 300 s of grid samples
    jaw = synthetic_jaw(seed, n)
    write_face_csv(tmp_path / "v.face.csv", jaw)
    face = pd.read_csv(tmp_path / "v.face.csv")
    # the app: frames at t = k / fps; the frame of a missing grid sample is not delivered (as a skipped frame)
    frame_of = {g: int(round(g * 100 / 1000.0 * fps)) for g in range(n)}
    gone = {frame_of[g] for g in range(n) if g not in jaw}
    c = YawnCue(lambda frame, t_ms: jaw[t_ms // 100], fps=fps, name=5)
    app, times = [], []
    for k in range(int(round((n - 1) / 10 * fps)) + 1):
        if k in gone:
            continue
        t = k / fps
        app.append(c.step(None, t)["alert"])
        times.append(int(round(t * 1000)))
    rules = [s["yawn"] for s in PR.video_states(face, None, times)]
    assert app == rules
    assert sum(app) > 100 and sum(not a for a in app) > 100                # both outcomes occur, many times
    near = [j for j in jaw.values() if j is not None and abs(j - 0.5) < 2e-4]
    assert len(near) > 20                                                  # the threshold's 4th decimal is exercised
