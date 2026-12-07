import json

import pytest

from ddd.measure import measure, to_markdown


def onehot(k):
    return [0.91 if j == k else 0.01 for j in range(10)]


def write_session(folder, file, fps, rows, standin=True):
    folder.mkdir(parents=True)
    session = {"source": {"kind": "file", "path": f"C:/clips/{file}", "fps": fps}, "model_sha256": "ab" * 32,
               "model": {"model": "toy", "labels": [f"L{k}" for k in range(10)], "standin": standin},
               "crop": {"mode": "4:3"}}
    (folder / "session.json").write_text(json.dumps(session), encoding="utf-8")
    with open(folder / "frames.jsonl", "w", encoding="utf-8") as f:
        for i, (raw, shown) in enumerate(rows):
            f.write(json.dumps({"i": i, "t": i / fps, "src_frame": i, "probs_raw": onehot(raw), "shown": shown}) + "\n")


@pytest.fixture()
def result(tmp_path):
    # clip a, 10 fps, 2 s: frames 0-9 labelled c1, frames 10-19 labelled c0
    rows_a = [(1, -1), (1, -1), (1, 1), (1, 1), (2, 1), (1, 1), (1, 1), (1, 1), (1, 1), (1, 1),
              (0, 1), (0, 1), (0, 0), (0, 0), (0, 0), (5, 0), (0, 0), (0, 0), (0, 0), (0, 0)]
    write_session(tmp_path / "s" / "20260101-000000-a", "a.mp4", 10, rows_a)
    # an older session of the same clip that must be ignored (newest wins)
    write_session(tmp_path / "s" / "20250101-000000-a", "a.mp4", 10, [(9, 9)] * 20)
    # clip b, 5 fps: frames 0-4 labelled c1 in [0, 1); frames 5.. are in a "none" segment (not scored)
    write_session(tmp_path / "s" / "20260101-000001-b", "b.mp4", 5, [(1, 1)] * 3 + [(3, 3)] * 2 + [(7, 7)] * 5)
    labels = {"clips": [
        {"file": "a.mp4", "segments": [{"start_s": 0.0, "end_s": 1.0, "class": "c1"}, {"start_s": 1.0, "end_s": 2.0, "class": "c0"}]},
        {"file": "b.mp4", "segments": [{"start_s": 0.0, "end_s": 1.0, "class": "c1"}, {"start_s": 1.0, "end_s": 2.0, "class": "none"}]},
        {"file": "c.mp4", "segments": [{"start_s": 0.0, "end_s": 3.0, "class": "c6"}]},
    ]}
    return measure(labels, tmp_path / "s")


def test_counts(result):
    c = {r["class"]: r for r in result["per_class"]}
    assert c["c1"]["frames"] == 15 and c["c0"]["frames"] == 10 and result["frames_scored"] == 25
    assert c["c1"]["raw_hits"] == 9 + 3            # a: 9 of 10 raw are 1; b: 3 of 5
    assert c["c1"]["shown_hits"] == 8 + 3          # a: 2 Not sure, 8 shown 1; b: 3
    assert c["c1"]["shown_not_sure"] == 2
    assert c["c0"]["raw_hits"] == 9 and c["c0"]["shown_hits"] == 8   # two lagging shown-1 frames after the change
    assert c["c1"]["seconds"] == 2.0 and c["c1"]["clips"] == 2 and c["c0"]["clips"] == 1
    # recall and precision
    assert c["c1"]["raw_recall"] == pytest.approx(12 / 15, abs=1e-4)
    assert c["c1"]["shown_recall"] == pytest.approx(11 / 15, abs=1e-4)
    assert c["c1"]["shown_precision"] == pytest.approx(11 / 13, abs=1e-4)   # shown 1 on 2 c0 frames too
    assert c["c0"]["raw_precision"] == 1.0 and c["c5"]["raw_predicted"] == 1   # the one c5 raw frame is on a c0 frame
    assert c["c0"]["raw_precision"] is not None and c["c0"]["shown_precision"] == 1.0


def test_matrices(result):
    shown, raw = result["shown_confusion"], result["raw_confusion"]
    assert shown[1][10] == 2 and shown[1][1] == 11 and shown[1][3] == 2
    assert shown[0][1] == 2 and shown[0][0] == 8
    assert raw[1][2] == 1 and raw[1][3] == 2 and raw[0][5] == 1
    assert sum(map(sum, shown)) == sum(map(sum, raw)) == 25


def test_no_footage_is_not_zero(result):
    c = {r["class"]: r for r in result["per_class"]}
    assert c["c6"]["footage"] is False and c["c6"]["raw_recall"] is None   # c.mp4 has no session
    assert c["c3"]["footage"] is False and c["c3"]["shown_predicted"] == 2 and c["c3"]["shown_precision"] is None
    assert result["clips_without_session"] == ["c.mp4"]
    md = to_markdown(result)
    assert "| c6 | L6 | no footage |" in md and "| c3 | L3 | no footage |" in md
    assert "meaningless" in md and "toy" in md
