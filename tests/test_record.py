import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from ddd import batch

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def standin(tmp_path_factory):
    from tools.make_standin_model import build
    d = tmp_path_factory.mktemp("models")
    build(d)
    return d / "standin_random"


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    p = tmp_path_factory.mktemp("clip") / "tiny.mp4"
    vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 180))
    rng = np.random.default_rng(3)
    for k in range(57):
        vw.write(np.full((180, 320, 3), (k * 4) % 256, np.uint8) + rng.integers(0, 20, (180, 320, 3), dtype=np.uint8))
    vw.release()
    return p


def test_batch_record(standin, clip, tmp_path):
    folder = batch.run(str(clip), str(standin), tmp_path, progress=False)
    cap = cv2.VideoCapture(str(clip))
    n_src = 0
    while cap.read()[0]:
        n_src += 1
    cap.release()
    lines = (folder / "frames.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(l) for l in lines]
    assert len(rows) == n_src == 57
    assert [r["src_frame"] for r in rows] == list(range(n_src))
    for r in rows:
        assert abs(sum(r["probs_raw"]) - 1) < 1e-3 and abs(sum(r["probs"]) - 1) < 1e-3
        assert r["t"] == pytest.approx(r["src_frame"] / 25, abs=1e-5)
        assert len(r["probs"]) == 10 and -1 <= r["shown"] < 10
    session = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    assert session["frames_processed"] == n_src and session["model"]["standin"] is True
    assert len(session["model_sha256"]) == 64
    assert session["runtime"]["intra_op_threads"] == 4
    events = json.loads((folder / "events.json").read_text(encoding="utf-8"))
    assert events == [r["event"] for r in rows if r["event"]]
    assert "alert_threshold" not in session and all("p_distracted" not in r for r in rows)


class FakeModel:
    """Seven classes, always 0.97 phone; no ONNX."""
    def __init__(self, **extra):
        from ddd.config import CropConfig
        from ddd.model import class_info
        seven = ["attentive", "phone", "eat_drink", "groom", "away", "yawn", "no_driver"]
        self.meta = {"model": "fake", "classes": seven, "labels": seven, **extra}
        self.info, self.crop, self.onnx_path = class_info(self.meta), CropConfig(), Path("fake.onnx")

    def infer(self, frame):
        return np.array([0.02, 0.97, 0.01, 0, 0, 0, 0]), 1.0

    def sha256(self):
        return "0" * 64

    def runtime_info(self):
        return {}


class FakeSource:
    kind, slug, width, height, fps = "file", "fake", 640, 480, 10.0

    def info(self):
        return {"kind": "file", "path": "fake.mp4", "fps": self.fps}


@pytest.mark.parametrize("extra", [{}, {"alert_threshold": 0.95}])
def test_alert_threshold_in_record(tmp_path, extra):
    from ddd.config import SmoothingConfig
    from ddd.core import Processor
    from ddd.record import Recorder
    model, cfg = FakeModel(**extra), SmoothingConfig()
    rec = Recorder(tmp_path, FakeSource(), model, cfg, mode="batch")
    proc = Processor(model, cfg, rec)
    states = [proc.step(None, k / 10, k) for k in range(10)]
    folder = rec.close()
    session = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    rows = [json.loads(l) for l in (folder / "frames.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows == states and rows[-1]["shown"] == 1 and rows[-1]["top"] == 1
    if extra:
        assert session["alert_threshold"] == 0.95 and all(r["p_distracted"] == round(0.98 / 1.0, 4) for r in rows)
    else:
        assert "alert_threshold" not in session and all("p_distracted" not in r for r in rows)


def test_alert_threshold_must_be_in_range():
    from ddd.model import alert_threshold
    assert alert_threshold({}) is None and alert_threshold({"alert_threshold": 0.95}) == 0.95
    for bad in (0.5, 1, 1.2):
        with pytest.raises(ValueError):
            alert_threshold({"alert_threshold": bad})


def test_two_sessions_in_the_same_second(tmp_path, monkeypatch):
    from datetime import datetime
    from ddd import record
    from ddd.config import SmoothingConfig
    fixed = datetime(2026, 1, 1, 12, 0, 0)
    monkeypatch.setattr(record, "datetime", type("D", (), {"now": staticmethod(lambda: fixed)}))
    dirs = [record.Recorder(tmp_path, FakeSource(), FakeModel(), SmoothingConfig(), mode="batch").close() for _ in range(3)]
    assert [d.name for d in dirs] == ["20260101-120000-fake", "20260101-120000-fake-2", "20260101-120000-fake-3"]
