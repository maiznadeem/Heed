"""Model pair loading (<name>.onnx + <name>.json), preprocessing and inference."""
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import config


def preprocess(frame_bgr: np.ndarray, size: int, crop: config.CropConfig | None = None) -> np.ndarray:
    """BGR frame -> crop to 4:3 (see CropConfig; None = no crop) -> RGB -> squash to size x size
    (bilinear, no letterbox) -> float32 NCHW, 0..255.

    The model was trained on 4:3 photos squashed to a square, so a wide frame is cropped to 4:3 first and
    then squashed the same way. Bilinear is Pillow's BILINEAR, the same resize the training export used.
    """
    if crop is not None:
        x, y, w, h = crop.rect(frame_bgr.shape[1], frame_bgr.shape[0])
        frame_bgr = frame_bgr[y:y + h, x:x + w]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    small = np.asarray(Image.fromarray(rgb).resize((size, size), Image.BILINEAR), dtype=np.float32)
    return np.ascontiguousarray(small.transpose(2, 0, 1)[None])


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / temperature
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


STATE_FARM = [f"c{i}" for i in range(10)]
STATE_FARM_SHORT = ["Safe", "Texting, R", "Phone, R", "Texting, L", "Phone, L", "Radio", "Drinking", "Reaching",
                    "Hair, makeup", "Passenger"]
STATE_FARM_TONES = ["ok"] + ["phone"] * 4 + ["warn"] * 5   # the page gives each "warn" class its own colour in order
TONES = ("ok", "phone", "warn", "idle")   # ok = attentive, idle = neither attentive nor distracted, others = distracted


def class_info(meta: dict) -> dict:
    """The model's class list for the page and the tools: ids, display names, short names and tones.
    `classes` defaults to c0..c(n-1); `short` defaults to today's short names for the State Farm ten, else `labels`;
    `tones` is derived from the ids when missing."""
    labels = list(meta["labels"])
    classes = list(meta.get("classes") or [f"c{i}" for i in range(len(labels))])
    short = list(meta.get("short") or (STATE_FARM_SHORT if classes == STATE_FARM else labels))
    tones = meta.get("tones")
    if not tones:
        tones = STATE_FARM_TONES if classes == STATE_FARM else [
            "ok" if c in ("attentive", "safe", "c0") else "phone" if "phone" in c else "idle" if c == "no_driver" else "warn"
            for c in classes]
    tones = list(tones)
    if not len(classes) == len(labels) == len(short) == len(tones) or not set(tones) <= set(TONES):
        raise ValueError(f"model classes/labels/short/tones disagree: {classes}, {labels}, {short}, {tones}")
    return {"classes": classes, "labels": labels, "short": short, "tones": tones}


def alert_threshold(meta: dict) -> float | None:
    """The model JSON's optional `alert_threshold` (0.5 < x < 1), which turns on the high-precision alert rule
    (smoothing.alert_state). None when absent."""
    x = meta.get("alert_threshold")
    if x is None:
        return None
    if not 0.5 < float(x) < 1:
        raise ValueError(f"alert_threshold must be in (0.5, 1), not {x}")
    return float(x)


W_NODE = "/feats/Concat_output_0"   # two-tower models: CLIP-B/16 ++ CLIP-L/14 features, unit norm per tower (3584)


def with_outputs(onnx_path: Path, names: list[str]):
    """The ONNX model with `names` added as graph outputs (needs the `onnx` package): the path itself when they already are,
    else the serialized model (a 1.5 GB two-tower model costs about 3 GB of RAM while it loads)."""
    import onnx
    m = onnx.load(str(onnx_path))
    have = {o.name for o in m.graph.output}
    if set(names) <= have:
        return str(onnx_path)
    m.graph.output.extend(onnx.ValueInfoProto(name=n) for n in names if n not in have)
    return m.SerializeToString()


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
    def __init__(self, model_arg: str | Path, crop: config.CropConfig | None = None):
        import onnxruntime as ort
        self.crop = crop if crop is not None else config.CropConfig()
        self.onnx_path, self.json_path = resolve(model_arg)
        self.meta = json.loads(self.json_path.read_text(encoding="utf-8"))
        self.size = int(self.meta["size"])
        self.info = class_info(self.meta)
        self.labels = self.info["labels"]
        self.temperature = float(self.meta.get("temperature") or 1.0)
        self.standin = bool(self.meta.get("standin", False))
        so = ort.SessionOptions()
        so.intra_op_num_threads = config.INTRA_OP_THREADS
        so.inter_op_num_threads = config.INTER_OP_THREADS
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")   # idle threads sleep instead of spinning
        so.add_session_config_entry("session.inter_op.allow_spinning", "0")
        # FUSE / FUSE_V read the towers' features (W) from the same forward pass, as a second output of this session
        self.extra = [W_NODE] if ("fuse" in self.meta or "fusev" in self.meta) else []
        src = with_outputs(self.onnx_path, self.extra) if self.extra else str(self.onnx_path)
        self.session = ort.InferenceSession(src, sess_options=so, providers=config.providers())
        self.feats: dict = {}                   # extra outputs of the last infer, by node name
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
        x = preprocess(frame_bgr, self.size, self.crop)
        t0 = time.perf_counter()
        out = self.session.run([self.output_name, *self.extra], {self.input_name: x})
        ms = (time.perf_counter() - t0) * 1000
        logits = out[0][0]
        if self.extra:
            self.feats = {n: v[0] for n, v in zip(self.extra, out[1:])}
        return softmax(logits, self.temperature), ms
