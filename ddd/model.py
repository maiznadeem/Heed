"""Model pair loading (<name>.onnx + <name>.json), preprocessing and inference."""
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import config


def preprocess(frame_bgr: np.ndarray, size: int) -> np.ndarray:
    """BGR frame -> RGB -> squash to size x size (bilinear, no crop, no letterbox) -> float32 NCHW, 0..255.

    Bilinear is Pillow's BILINEAR, the same resize the training export used for its parity check.
    """
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    small = np.asarray(Image.fromarray(rgb).resize((size, size), Image.BILINEAR), dtype=np.float32)
    return np.ascontiguousarray(small.transpose(2, 0, 1)[None])


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / temperature
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def resolve(model_arg: str | Path) -> tuple[Path, Path]:
    """`models/<name>` (with or without .onnx/.json) -> (onnx path, json path)."""
    p = Path(model_arg)
    if p.suffix in (".onnx", ".json"):
        p = p.with_suffix("")
    js = p.with_suffix(".json")
    if not js.exists():
        raise FileNotFoundError(f"model description not found: {js}")
    meta = json.loads(js.read_text(encoding="utf-8"))
    onnx = p.with_suffix(".onnx")
    if not onnx.exists() and meta.get("file"):
        onnx = js.parent / meta["file"]
    if not onnx.exists():
        raise FileNotFoundError(f"model weights not found: {onnx}")
    return onnx, js


class Model:
    def __init__(self, model_arg: str | Path):
        import onnxruntime as ort
        self.onnx_path, self.json_path = resolve(model_arg)
        self.meta = json.loads(self.json_path.read_text(encoding="utf-8"))
        self.size = int(self.meta["size"])
        self.labels = list(self.meta["labels"])
        self.temperature = float(self.meta.get("temperature") or 1.0)
        self.standin = bool(self.meta.get("standin", False))
        so = ort.SessionOptions()
        so.intra_op_num_threads = config.INTRA_OP_THREADS
        so.inter_op_num_threads = config.INTER_OP_THREADS
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")   # idle threads sleep instead of spinning
        so.add_session_config_entry("session.inter_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(self.onnx_path), sess_options=so, providers=config.PROVIDERS)
        self.input_name = self.meta.get("input_name") or self.session.get_inputs()[0].name
        self.output_name = self.meta.get("output_name") or self.session.get_outputs()[0].name
        self.ort_version = ort.__version__

    def sha256(self) -> str:
        return hashlib.sha256(self.onnx_path.read_bytes()).hexdigest()

    def runtime_info(self) -> dict:
        return {"onnxruntime": self.ort_version, "providers": self.session.get_providers(),
                "intra_op_threads": config.INTRA_OP_THREADS, "inter_op_threads": config.INTER_OP_THREADS}

    def infer(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, float]:
        """-> (probabilities from softmax(logits / temperature), inference milliseconds)."""
        x = preprocess(frame_bgr, self.size)
        t0 = time.perf_counter()
        logits = self.session.run([self.output_name], {self.input_name: x})[0][0]
        ms = (time.perf_counter() - t0) * 1000
        return softmax(logits, self.temperature), ms
