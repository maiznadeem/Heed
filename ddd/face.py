"""The driver's face, as the FUSE student's training features measured it (FACEX 1536 | LMK56 56 | GEOM 13 of each token).

The same steps as the training feature extraction, behaviour unchanged:
- the driver = the largest face YuNet finds on the app's 4:3 view (score >= 0.6, detected at <= 640 px);
- GEOM: 13 numbers from its box, score and 5 points; no face = [0] * 12 + [1];
- LMK56: MediaPipe Face Landmarker on a 256-px square crop 1.6x the box: 52 blendshapes, yaw, pitch, roll, found = 1; else 0s;
- FACEX: CLIP-B/16 [CLS ++ patch mean] (raw, 1536) of the same square crop, RGB, Pillow bilinear to 224; no face = 0s.
Needs `mediapipe` and two model files: yunet.onnx (OpenCV Zoo YuNet, MIT) and face_landmarker.task (Google MediaPipe Face
Landmarker, Apache 2.0), plus the CLIP-B face tower: a `--probe clip` model from training/ddtrain.py, read at its node
/feats/Concat_2_output_0 (see docs/FUSE-SHIP.md)."""
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

MARGIN, SIDE, MIN_SCORE, DET_MAX, N_BLEND = 1.6, 256, 0.6, 640, 52
FX_NODE = "/feats/Concat_2_output_0"


def detector(path: str | Path):
    return cv2.FaceDetectorYN.create(str(path), "", (320, 320), MIN_SCORE, 0.3, 50)


def find_all(det, view: np.ndarray) -> list:
    """BGR view -> every face as (box (x, y, w, h), score, 5 points [5, 2]) in view pixels, largest first."""
    h, w = view.shape[:2]
    s = min(1.0, DET_MAX / max(h, w))
    small = view if s == 1.0 else cv2.resize(view, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    det.setInputSize((small.shape[1], small.shape[0]))
    _, F = det.detect(small)
    if F is None or not len(F):
        return []
    F = F[np.argsort(-(F[:, 2] * F[:, 3]))] / np.r_[[s] * 14, [1]]
    return [(tuple(float(v) for v in f[:4]), float(f[14]), f[4:14].reshape(5, 2)) for f in F]


def geometry(face, shape) -> np.ndarray:
    """13 numbers: box centre and size (share of the view), score, nose offset from the eye centre, eye-line angle, mouth
    width, mouth-to-nose height (per eye distance), eye distance per box width, nose offset from the box centre, no_face."""
    if face is None:
        return np.r_[np.zeros(12, np.float32), 1.0].astype(np.float32)
    (x, y, bw, bh), sc, L = face
    H, W = shape[:2]
    re, le, no, rm, lm = L
    em, mm = (re + le) / 2, (rm + lm) / 2
    d = max(np.linalg.norm(le - re), 1e-3)
    g = [(x + bw / 2) / W, (y + bh / 2) / H, bw / W, bh / H, sc, (no[0] - em[0]) / d, (no[1] - em[1]) / d,
         math.atan2(le[1] - re[1], le[0] - re[0]), np.linalg.norm(lm - rm) / d, (mm[1] - no[1]) / d, d / max(bw, 1e-3),
         (no[0] - (x + bw / 2)) / max(bw, 1e-3), 0.0]
    return np.asarray(g, np.float32)


def square(view: np.ndarray, box) -> tuple[np.ndarray, int]:
    """The square MARGIN x the larger box side, centred on the box, black outside the view -> (crop, side)."""
    x, y, bw, bh = box
    side = max(bw, bh) * MARGIN
    x0, y0 = int(round(x + bw / 2 - side / 2)), int(round(y + bh / 2 - side / 2))
    n = max(int(round(side)), 8)
    H, W = view.shape[:2]
    pad = max(0, -x0, -y0, x0 + n - W, y0 + n - H)
    v = cv2.copyMakeBorder(view, pad, pad, pad, pad, cv2.BORDER_CONSTANT) if pad else view
    return v[y0 + pad:y0 + pad + n, x0 + pad:x0 + pad + n], n


def crop256(view, box):
    if box is None:
        return None
    c, n = square(view, box)
    return cv2.resize(c, (SIDE, SIDE), interpolation=cv2.INTER_AREA if n > SIDE else cv2.INTER_LINEAR)


def crop224(view, box):
    """The FACEX input: the square crop, RGB, Pillow bilinear to 224 -> float32 [3, 224, 224], 0..255."""
    if box is None:
        return None
    c, _ = square(view, box)
    return np.asarray(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)).resize((224, 224), Image.BILINEAR), np.float32).transpose(2, 0, 1)


def pose(matrix) -> tuple[float, float, float]:
    """Facial transformation matrix -> (yaw, pitch, roll) in degrees."""
    R = np.asarray(matrix)[:3, :3]
    return (math.degrees(math.atan2(-R[2, 0], math.hypot(R[2, 1], R[2, 2]))), math.degrees(math.atan2(R[2, 1], R[2, 2])),
            math.degrees(math.atan2(R[1, 0], R[0, 0])))


class Landmarker:
    """MediaPipe Face Landmarker (image mode) on the 256-px BGR crop -> LMK56, zeros when no face mesh is found."""
    def __init__(self, task_path: str | Path):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self.mp = mp
        o = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(task_path)), num_faces=1,
                                         output_face_blendshapes=True, output_facial_transformation_matrixes=True,
                                         min_face_detection_confidence=0.3, min_face_presence_confidence=0.3)
        self.lm = vision.FaceLandmarker.create_from_options(o)

    def __call__(self, c) -> np.ndarray:
        out = np.zeros(56, np.float32)
        if c is None:
            return out
        r = self.lm.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=cv2.cvtColor(c, cv2.COLOR_BGR2RGB)))
        if r.face_blendshapes:
            out[:N_BLEND] = [b.score for b in r.face_blendshapes[0]][:N_BLEND]
            out[52:55] = pose(r.facial_transformation_matrixes[0])
            out[55] = 1.0
        return out


class FaceTokens:
    """BGR app view -> FACEX [1536] ++ LMK56 [56] ++ GEOM [13] (float32, 1605), the token's order after W."""
    def __init__(self, yunet: str | Path, landmarker: str | Path, facex_onnx: str | Path, providers=None):
        import onnxruntime as ort
        from . import config
        self.det, self.lm = detector(yunet), Landmarker(landmarker)
        so = ort.SessionOptions()
        so.intra_op_num_threads, so.inter_op_num_threads = config.INTRA_OP_THREADS, 1
        from .model import with_outputs                  # any `--probe clip` model has the node inside; it becomes an output
        self.fx = ort.InferenceSession(with_outputs(Path(facex_onnx), [FX_NODE]), sess_options=so,
                                       providers=providers or config.providers())
        self.fx_in = self.fx.get_inputs()[0].name

    def __call__(self, view: np.ndarray) -> np.ndarray:
        A = find_all(self.det, view)
        face = A[0] if A else None
        box = face[0] if face else None
        c = crop224(view, box)
        fx = np.zeros(1536, np.float32) if c is None else self.fx.run([FX_NODE], {self.fx_in: c[None]})[0][0].astype(np.float32)
        return np.concatenate([fx, self.lm(crop256(view, box)), geometry(face, view.shape)])
