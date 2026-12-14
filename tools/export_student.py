"""Export one trained FUSE student fold model to ONNX and prove it matches torch.

    python tools/export_student.py --ckpt temporal_f1.0_k0.best.pt --strips STRIPS.npz --out heed_fuse_k0.onnx [--n 500]

- The module: tools/fuse_student.py build(torch, 5189, 9, 7, frames) with frames = all 9 tiles for arm "temporal" (the shipped
  arm) and the middle tile for "mid", read from the checkpoint's name <arm>_f<frac>_k<fold>.best.pt (a state_dict, loaded with
  weights_only=True).
- The ONNX: inputs x [1, 9, 5189] float32 and ok [1, 9] bool, output logits [1, 7] (opset 17, the TorchScript exporter;
  batch 1, as the app runs it). ddd.fuse.OnnxStudent reads exactly this.
- The check: the first --n strips of STRIPS.npz (X [N, 9, 5189], frame_ok [N, 9]: real token strips) through torch and
  onnxruntime (CPU), one strip at a time; max |softmax difference| over every strip and head must be <= --max-diff (1e-4).
  Fewer than --n strips, or a larger difference: REFUSED, exit 2, and the ONNX is renamed <out>.REFUSED so it cannot ship.
- Writes <out>.json: the result, the sha256 of the ONNX and the checkpoint, and the counts. CPU only.
Needs torch, onnx and onnxruntime (not the app's dependencies: this runs where the weights are)."""
import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D, TILES, HEADS = 5189, 9, 7


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_build():
    import importlib.util
    spec = importlib.util.spec_from_file_location("fuse_student", HERE / "fuse_student.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build


def softmax(z):
    z = np.asarray(z, np.float64)
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python tools/export_student.py", description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", required=True, type=Path, help="<arm>_f<frac>_k<fold>.best.pt (a state_dict)")
    ap.add_argument("--strips", required=True, type=Path, help="STRIPS.npz with X [N, 9, 5189] and frame_ok [N, 9]")
    ap.add_argument("--out", required=True, type=Path, help="the ONNX to write")
    ap.add_argument("--n", type=int, default=500, help="strips to check (at least 500 real strips for a release)")
    ap.add_argument("--max-diff", type=float, default=1e-4)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(argv)
    m_ = re.match(r"(\w+?)_f([0-9.]+)_k(\d+)$", a.ckpt.name.removesuffix(".best.pt"))
    if not a.ckpt.name.endswith(".best.pt") or not m_ or m_.group(1) not in ("temporal", "mid"):
        raise SystemExit(f"REFUSED: {a.ckpt.name} is not <temporal|mid>_f<frac>_k<fold>.best.pt")
    arm = m_.group(1)
    import onnxruntime as ort
    import torch
    torch.set_num_threads(a.threads)
    build = load_build()
    frames = [TILES // 2] if arm == "mid" else list(range(TILES))
    m = build(torch, D, TILES, HEADS, frames)
    m.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=True))
    m.eval()

    Z = np.load(a.strips)
    X, OK = Z["X"], Z["frame_ok"]
    if X.ndim != 3 or X.shape[1:] != (TILES, D) or OK.shape != X.shape[:2]:
        raise SystemExit(f"REFUSED: strips X {X.shape} / frame_ok {OK.shape}, need [N, {TILES}, {D}] / [N, {TILES}]")
    n = min(a.n, len(X))
    res = {"ckpt": str(a.ckpt), "ckpt_sha256": sha(a.ckpt), "arm": arm, "fuse_student_py_sha256": sha(HERE / "fuse_student.py"),
           "strips": str(a.strips), "n_checked": n, "n_wanted": a.n, "max_diff_allowed": a.max_diff}

    x0, ok0 = torch.from_numpy(X[:1].astype(np.float32)), torch.from_numpy(OK[:1].astype(bool))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    # traced WITH grad on: under no_grad an eval TransformerEncoderLayer takes its fused fast path
    # (aten::_transformer_encoder_layer_fwd), which has no ONNX export. The reference below runs under no_grad, like inference.
    torch.onnx.export(m, (x0, ok0), str(a.out), input_names=["x", "ok"], output_names=["logits"], opset_version=17, dynamo=False)
    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    s = ort.InferenceSession(str(a.out), sess_options=so, providers=["CPUExecutionProvider"])
    diff, agree = 0.0, 0
    with torch.no_grad():
        for i in range(n):
            x, ok = X[i:i + 1].astype(np.float32), OK[i:i + 1].astype(bool)
            pt = softmax(m(torch.from_numpy(x), torch.from_numpy(ok)).numpy()[0])
            po = softmax(s.run(["logits"], {"x": x, "ok": ok})[0][0])
            diff = max(diff, float(np.abs(pt - po).max()))
            agree += int(np.argmax(pt) == np.argmax(po))
    res.update({"max_softmax_diff": diff, "argmax_agree": agree, "onnx_sha256": sha(a.out)})
    why = (f"only {n} strips, need {a.n}" if n < a.n else
           f"max |softmax diff| {diff:.3g} > {a.max_diff}" if not diff <= a.max_diff else None)
    res["pass"] = why is None
    if why:
        res["why"] = why
        os.replace(a.out, a.out.with_name(a.out.name + ".REFUSED"))
    Path(str(a.out) + ".json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(("PASS" if why is None else f"REFUSED: {why}") + f" | strips {n} | max |softmax diff| {diff:.3g} | argmax agree {agree}/{n}"
          f" | {a.out if why is None else a.out.name + '.REFUSED'}")
    return 0 if why is None else 2


if __name__ == "__main__":
    sys.exit(main())
