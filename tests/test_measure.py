import json

import pytest

from ddd.measure import measure, to_markdown


def onehot(k, n=10):
    return [0.91 if j == k else 0.01 for j in range(n)]


def write_session(folder, file, fps, rows, standin=True, model=None, src_frames=None):
    folder.mkdir(parents=True)
    model = model or {"model": "toy", "labels": [f"L{k}" for k in range(10)], "standin": standin}
    session = {"source": {"kind": "file", "path": f"C:/clips/{file}", "fps": fps}, "model_sha256": "ab" * 32,
               "model": model, "crop": {"mode": "4:3"}}
    (folder / "session.json").write_text(json.dumps(session), encoding="utf-8")
    n = len(model["labels"])
    with open(folder / "frames.jsonl", "w", encoding="utf-8") as f:
        for i, (raw, shown) in enumerate(rows):
            src = i if src_frames is None else src_frames[i]
            f.write(json.dumps({"i": i, "t": i / fps, "src_frame": src, "probs_raw": onehot(raw, n), "shown": shown}) + "\n")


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


def test_class_list_from_the_model(tmp_path):
    seven = ["attentive", "phone", "eat_drink", "groom", "away", "yawn", "no_driver"]
    model = {"model": "seven", "classes": seven, "labels": [s.title() for s in seven]}
    # 10 fps, 2 s: frames 0-9 labelled phone, frames 10-19 labelled no_driver
    rows = [(1, 1)] * 8 + [(0, 1)] * 2 + [(6, -1)] * 3 + [(6, 6)] * 7
    write_session(tmp_path / "s" / "20260101-000000-a", "a.mp4", 10, rows, model=model)
    labels = {"clips": [{"file": "a.mp4", "segments": [
        {"start_s": 0.0, "end_s": 1.0, "class": "phone"}, {"start_s": 1.0, "end_s": 2.0, "class": "no_driver"},
        {"start_s": 2.0, "end_s": 3.0, "class": "c1"}]}]}   # not one of this model's classes: not scored
    m = measure(labels, tmp_path / "s")
    c = {r["class"]: r for r in m["per_class"]}
    assert list(c) == seven and c["phone"]["label"] == "Phone" and m["frames_scored"] == 20
    assert c["phone"]["raw_hits"] == 8 and c["phone"]["shown_hits"] == 10 and c["attentive"]["raw_predicted"] == 2
    assert c["no_driver"]["shown_hits"] == 7 and c["no_driver"]["shown_not_sure"] == 3
    assert len(m["shown_confusion"]) == 7 and len(m["shown_confusion"][0]) == 8 and len(m["raw_confusion"][0]) == 7
    md = to_markdown(m)
    assert "| true \\ predicted | attentive | phone | eat_drink |" in md and "| eat_drink (no footage) |" in md
    assert m["alerts"] is None and "## Alerts" not in md


def test_looped_session_scores_the_first_pass_only(tmp_path):
    # --loop: 10 fps clip of 10 frames played twice and a bit, src_frame restarts at 0; frame 4 skipped (lag) on pass 1
    src = [0, 1, 2, 3, 5, 6, 7, 8, 9] + list(range(10)) + [0, 1, 2]
    rows = [(1, 1)] * 9 + [(0, 0)] * 13                  # the later passes would all be wrong if they were scored
    write_session(tmp_path / "s" / "20260101-000000-a", "a.mp4", 10, rows, src_frames=src)
    labels = {"clips": [{"file": "a.mp4", "segments": [{"start_s": 0.0, "end_s": 1.0, "class": "c1"}]}]}
    m = measure(labels, tmp_path / "s")
    c1 = next(r for r in m["per_class"] if r["class"] == "c1")
    assert m["frames_scored"] == 9 and c1["raw_hits"] == 9 and c1["shown_hits"] == 9
    assert m["frames_after_first_pass"] == 13 and m["clips"][0]["frames_after_first_pass"] == 13
    md = to_markdown(m)
    assert "13 frames after the first pass not scored (--loop)" in md and "Only the first pass" in md


def test_still_session_scores_its_last_row_only(tmp_path):
    # a photo: fed still_frames (17) times at src_frame 0 for the smoother's hold; only the held decision (last row) counts
    d = tmp_path / "s" / "20260101-000000-p"
    write_session(d, "p.jpg", 30, [(1, -1)] * 15 + [(1, 1)] * 2, src_frames=[0] * 17)
    session = json.loads((d / "session.json").read_text(encoding="utf-8"))
    session["source"]["still_frames"] = 17
    (d / "session.json").write_text(json.dumps(session), encoding="utf-8")
    m = measure({"clips": [{"file": "p.jpg", "segments": [{"start_s": 0.0, "end_s": 1.0, "class": "c1"}]}]}, tmp_path / "s")
    c1 = next(r for r in m["per_class"] if r["class"] == "c1")
    assert m["frames_scored"] == 1 and c1["shown_hits"] == 1 and c1["shown_not_sure"] == 0
    assert m["frames_after_first_pass"] == 0


def test_unlooped_session_reports_nothing_left_out(result):
    assert result["frames_after_first_pass"] == 0 and "Only the first pass" not in to_markdown(result)


def test_alerts(tmp_path):
    seven = ["attentive", "phone", "eat_drink", "groom", "away", "yawn", "no_driver"]
    model = {"model": "seven", "classes": seven, "labels": seven, "alert_threshold": 0.95}
    # 10 fps, 3 s: frames 0-9 phone, 10-19 attentive, 20-29 eat_drink
    rows = ([(1, 1)] * 6 + [(1, 2)] * 2 + [(1, -1)] * 2       # phone: 8 alerts (6 as phone, 2 as eat_drink), 2 Not sure
            + [(0, 0)] * 8 + [(1, 1)] + [(0, 6)]              # attentive: 1 false alert, 1 shown no_driver
            + [(2, 2)] * 3 + [(2, -1)] * 2 + [(2, 0)] * 5)    # eat_drink: 3 alerts
    write_session(tmp_path / "s" / "20260101-000000-a", "a.mp4", 10, rows, model=model)
    labels = {"clips": [{"file": "a.mp4", "segments": [
        {"start_s": 0.0, "end_s": 1.0, "class": "phone"}, {"start_s": 1.0, "end_s": 2.0, "class": "attentive"},
        {"start_s": 2.0, "end_s": 3.0, "class": "eat_drink"}]}]}
    m = measure(labels, tmp_path / "s")
    a = m["alerts"]
    assert a["threshold"] == 0.95 and a["alerts"] == 12 and a["alerts_correct"] == 11 and a["distracted_frames"] == 20
    assert a["precision"] == pytest.approx(11 / 12, abs=1e-4) and a["recall"] == pytest.approx(11 / 20, abs=1e-4)
    per = {r["class"]: r for r in a["per_true_class"]}
    assert per["phone"]["shown_distracted"] == 8 and per["phone"]["rate"] == 0.8 and per["phone"]["distracted"]
    assert per["eat_drink"]["rate"] == 0.3 and per["attentive"]["rate"] == 0.1 and not per["attentive"]["distracted"]
    assert per["groom"]["frames"] == 0 and per["groom"]["rate"] is None
    md = to_markdown(m)
    assert "## Alerts (alert_threshold 0.95)" in md and "precision 0.92" in md and "recall 0.55" in md
    assert "| phone | yes | 10 | 8 | 0.80 |" in md and "| groom |" not in md.split("## Alerts")[1].split("## Clips")[0]
    assert m["shown_confusion"][1][2] == 2   # existing tables unchanged
