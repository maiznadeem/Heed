import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def random_student(tmp_path_factory):
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from tools.export_student import D, HEADS, TILES, load_build
    d = tmp_path_factory.mktemp("student")
    torch.manual_seed(0)
    m = load_build()(torch, D, TILES, HEADS, list(range(TILES)))
    torch.save(m.state_dict(), d / "temporal_f1.0_k0.best.pt")
    r = np.random.default_rng(0)
    X = r.normal(0, 1, (8, TILES, D)).astype(np.float16)
    ok = np.ones((8, TILES), bool)
    ok[1, :3] = False
    X[~ok] = 0
    np.savez(d / "STRIPS.npz", X=X, frame_ok=ok)
    return d


def test_export_passes_on_random_weights(random_student):
    from tools.export_student import main
    d = random_student
    out = d / "k0.onnx"
    assert main(["--ckpt", str(d / "temporal_f1.0_k0.best.pt"), "--strips", str(d / "STRIPS.npz"), "--out", str(out),
                 "--n", "8", "--threads", "2"]) == 0
    res = json.loads(Path(str(out) + ".json").read_text(encoding="utf-8"))
    assert res["pass"] and res["n_checked"] == 8 and res["max_softmax_diff"] <= 1e-4 and res["argmax_agree"] == 8
    from ddd.fuse import OnnxStudent
    p = OnnxStudent(out, providers=["CPUExecutionProvider"])(np.zeros((9, 5189), np.float32), np.ones(9, bool))
    assert p.shape == (7,) and abs(p.sum() - 1) < 1e-6


def test_export_refuses_too_few_strips_and_bad_names(random_student):
    from tools.export_student import main
    d = random_student
    out = d / "few.onnx"
    assert main(["--ckpt", str(d / "temporal_f1.0_k0.best.pt"), "--strips", str(d / "STRIPS.npz"), "--out", str(out),
                 "--n", "500", "--threads", "2"]) == 2
    assert not out.exists() and (d / "few.onnx.REFUSED").exists()
    assert "only 8 strips" in json.loads((d / "few.onnx.json").read_text(encoding="utf-8"))["why"]
    with pytest.raises(SystemExit):
        main(["--ckpt", str(d / "model.pt"), "--strips", str(d / "STRIPS.npz"), "--out", str(out)])
