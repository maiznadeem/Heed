"""Builds models/standin_random.onnx + .json: a tiny seeded random conv net with the real model's contract.

Input "frames" float32 [N,3,224,224] RGB 0..255 (normalised inside the graph); output "logits" [N,10].
Its numbers mean nothing: it only lets the app be built and tested before the trained models arrive.
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

SIZE, SEED = 224, 20261208
LABELS = ["Safe driving", "Texting, right hand", "On the phone, right hand", "Texting, left hand",
          "On the phone, left hand", "Operating the radio", "Drinking", "Reaching behind", "Hair and makeup",
          "Talking to passenger"]


def build(out_dir: Path) -> Path:
    rng = np.random.default_rng(SEED)
    f = lambda *s, k=1.0: (rng.standard_normal(s) * k).astype(np.float32)
    inits = [
        numpy_helper.from_array(np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 3, 1, 1) * 255, "mean"),
        numpy_helper.from_array(np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 3, 1, 1) * 255, "std"),
        numpy_helper.from_array(f(16, 3, 3, 3, k=0.4), "w1"), numpy_helper.from_array(f(16, k=0.1), "b1"),
        numpy_helper.from_array(f(32, 16, 3, 3, k=0.15), "w2"), numpy_helper.from_array(f(32, k=0.1), "b2"),
        numpy_helper.from_array(f(32, 10, k=0.3), "wf"), numpy_helper.from_array(f(10, k=0.2), "bf"),
        numpy_helper.from_array(np.array(1e-5, np.float32), "eps"),
    ]
    N = helper.make_node
    nodes = [
        N("Sub", ["frames", "mean"], ["x0"]), N("Div", ["x0", "std"], ["x1"]),
        N("Conv", ["x1", "w1", "b1"], ["c1"], strides=[4, 4], pads=[1, 1, 1, 1]), N("Relu", ["c1"], ["r1"]),
        N("MaxPool", ["r1"], ["p1"], kernel_shape=[2, 2], strides=[2, 2]),
        N("Conv", ["p1", "w2", "b2"], ["c2"], strides=[2, 2], pads=[1, 1, 1, 1]), N("Relu", ["c2"], ["r2"]),
        N("GlobalAveragePool", ["r2"], ["g"]), N("Flatten", ["g"], ["v"], axis=1),
        # standardise the pooled features per image, so the random output depends on the picture
        # instead of being dominated by one common-mode direction
        N("ReduceMean", ["v"], ["mu"], axes=[1], keepdims=1), N("Sub", ["v", "mu"], ["d"]),
        N("Mul", ["d", "d"], ["d2"]), N("ReduceMean", ["d2"], ["var"], axes=[1], keepdims=1),
        N("Add", ["var", "eps"], ["ve"]), N("Sqrt", ["ve"], ["sd"]), N("Div", ["d", "sd"], ["z"]),
        N("Gemm", ["z", "wf", "bf"], ["logits"]),
    ]
    graph = helper.make_graph(
        nodes, "standin_random",
        [helper.make_tensor_value_info("frames", TensorProto.FLOAT, ["batch", 3, SIZE, SIZE])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 10])], inits)
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], producer_name="ddd-standin")
    m.ir_version = 8
    onnx.checker.check_model(m)
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx.save(m, out_dir / "standin_random.onnx")
    meta = {"model": "stand-in, random weights", "file": "standin_random.onnx", "input_name": "frames",
            "output_name": "logits", "input": "float32 NCHW RGB 0..255, frame squashed to size x size (bilinear)",
            "size": SIZE, "classes": [f"c{i}" for i in range(10)], "labels": LABELS, "temperature": 1.0,
            "held_out_driver_accuracy": None, "standin": True, "seed": SEED}
    (out_dir / "standin_random.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return out_dir / "standin_random.onnx"


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "models"
    print(build(out))
