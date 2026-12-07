"""Writes the plumbing-test clip: the ten generated stills c0..c9, 1920x1080, 30 fps,
~4 s each with a slow push-in and 0.4 s cross-fades. Not a measure of accuracy.

python tools/make_stills_clip.py [--stills DIR] [--out FILE]
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

STILLS = Path("G:/Claude/workspace/himaiz/scratch/distracted-driver/pictures-v5")
OUT = Path("G:/Claude/workspace/distracted-driver/scratch/detector/clips/stills-demo.mp4")
W, H, FPS = 1920, 1080, 30
HOLD, FADE, PUSH = 4.0, 0.4, 0.06   # seconds per still (incl. its fade-in), fade length, zoom gained per still


def cover(img: np.ndarray, zoom: float) -> np.ndarray:
    """Scale to cover W x H, zoomed in by `zoom`, centre crop."""
    h, w = img.shape[:2]
    s = max(W / w, H / h) * zoom
    M = np.float32([[s, 0, W / 2 - s * w / 2], [0, s, H / 2 - s * h / 2]])
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stills", type=Path, default=STILLS)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    paths = [next(a.stills.glob(f"c{i}-*.png")) for i in range(10)]
    imgs = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in paths]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(a.out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    per, fade = round(HOLD * FPS), round(FADE * FPS)
    span = per + fade                     # each still is on screen for its hold plus the next fade
    total = per * len(imgs) + fade        # last still finishes with no fade
    for f in range(total):
        k = min(f // per, len(imgs) - 1)
        local = f - k * per
        frame = cover(imgs[k], 1.0 + PUSH * local / span)
        if local < fade and k > 0:        # cross-fade in from the previous still
            prev = cover(imgs[k - 1], 1.0 + PUSH * (per + local) / span)
            w = (local + 1) / (fade + 1)
            frame = cv2.addWeighted(frame, w, prev, 1 - w, 0)
        vw.write(frame)
    vw.release()
    print(f"{a.out}  {total} frames, {total / FPS:.1f} s, from {[p.name for p in paths]}")


if __name__ == "__main__":
    main()
