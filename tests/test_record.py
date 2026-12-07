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
