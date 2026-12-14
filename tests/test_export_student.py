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


@pytest.fixture(scope="module")
def random_away(tmp_path_factory, random_student):
    """An away head (K = 1) with random weights, plus the student's checkpoint under a seed name; the student's strips."""
    torch = pytest.importorskip("torch")
    from tools.export_student import D, TILES, load_build
    d = random_student
    torch.manual_seed(1)
    m = load_build()(torch, D, TILES, 1, list(range(TILES)))
    torch.save(m.state_dict(), d / "away_f1.0_k1.best.pt")
    (d / "temporal_f1.0_k0_s3.best.pt").write_bytes((d / "temporal_f1.0_k0.best.pt").read_bytes())
    return d


def test_export_away_head_k1(random_away):
    from tools.export_student import main
    d = random_away
    out = d / "away_k1.onnx"
    assert main(["--ckpt", str(d / "away_f1.0_k1.best.pt"), "--strips", str(d / "STRIPS.npz"), "--out", str(out),
                 "--n", "8", "--threads", "1", "--tau", "0.5"]) == 0
    res = json.loads(Path(str(out) + ".json").read_text(encoding="utf-8"))
    assert res["pass"] and res["arm"] == "away" and res["outputs"] == 1 and res["n_checked"] == 8
    assert res["max_sigmoid_diff"] <= 1e-4 and "max_softmax_diff" not in res and "argmax_agree" not in res
    assert res["tau"] == 0.5 and res["decision_agree"] == 8
    import onnx
    g = onnx.load(str(out)).graph
    assert [i.name for i in g.input] == ["x", "ok"] and [o.name for o in g.output] == ["logits"]
    assert [d_.dim_value for d_ in g.output[0].type.tensor_type.shape.dim] == [1, 1]
    from ddd.fuse import OnnxAway
    q = OnnxAway(out, providers=["CPUExecutionProvider"])(np.zeros((9, 5189), np.float32), np.ones(9, bool))
    assert isinstance(q, float) and 0 < q < 1


def test_export_student_seed_name_and_tau(random_away):
    from tools.export_student import main
    d = random_away
    out = d / "k0_s3.onnx"
    assert main(["--ckpt", str(d / "temporal_f1.0_k0_s3.best.pt"), "--strips", str(d / "STRIPS.npz"), "--out", str(out),
                 "--n", "8", "--threads", "1", "--tau", "0.96"]) == 0
    res = json.loads(Path(str(out) + ".json").read_text(encoding="utf-8"))
    assert res["pass"] and res["outputs"] == 7 and res["argmax_agree"] == 8 and res["decision_agree"] == 8
    for bad in (["--tau", "1.0"], ["--tau", "0"]):
        with pytest.raises(SystemExit):
            main(["--ckpt", str(d / "away_f1.0_k1.best.pt"), "--strips", str(d / "STRIPS.npz"), "--out", str(out), *bad])
    with pytest.raises(SystemExit):
        main(["--ckpt", str(d / "verifier_f1.0_k0.best.pt"), "--strips", str(d / "STRIPS.npz"), "--out", str(out)])


def test_decision_rule():
    from tools.export_student import decision, probs
    assert decision(np.array([0.94]), 1, 0.94) and not decision(np.array([0.9399]), 1, 0.94)
    p = np.array([0.02, 0.5, 0.2, 0.1, 0.1, 0.06, 0.02])                      # s = 0.96 / 0.98
    assert decision(p, 7, 0.97) and not decision(p, 7, 0.98)
    assert not decision(np.array([0, 0, 0, 0, 0, 0, 1.0]), 7, 0.5)
    np.testing.assert_allclose(probs(np.array([0.0]), 1), [0.5])
    np.testing.assert_allclose(probs(np.zeros(7), 7).sum(), 1.0)
