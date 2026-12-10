"""ddtrain.vlog_trees reads every labels.csv tree of the vlog-frames dataset, not only the first."""
import importlib.util, pathlib, sys

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("torch")                    # ddtrain imports torch at the top

def _load():
    p = pathlib.Path(__file__).resolve().parents[1] / "training" / "ddtrain.py"
    spec = importlib.util.spec_from_file_location("ddtrain_under_test", p)
    m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m; spec.loader.exec_module(m)
    return m

def _trees(tmp_path):
    cols = ["file", "video", "channel", "subject_is_driver", "t", "label", "conf", "moving", "kind"]
    for name, n in (("heed_vlog_frames_v2", 3), ("heed_vlog_frames_v3", 2)):
        d = tmp_path / name; d.mkdir()
        pd.DataFrame([[f"f/{i:06d}.jpg", "0012", f"{name}-p{i}", "yes", 1.5, "c0", "high", "y", "dense"]
                      for i in range(n)], columns=cols).to_csv(d / "labels.csv", index=False)
    return [str(tmp_path / "heed_vlog_frames_v3" / "labels.csv"), str(tmp_path / "heed_vlog_frames_v2" / "labels.csv")]


def test_sealed_groups_are_dropped_and_required(tmp_path, monkeypatch):
    hits = _trees(tmp_path); m = _load()
    monkeypatch.delenv("HEED_SEALED", raising=False)
    with pytest.raises(AssertionError):
        m.vlog_trees(hits)                                               # two trees and no sealed list: refuse
    sl = tmp_path / "sealed_groups.csv"
    pd.DataFrame({"source": ["x", "x"], "group": ["heed_vlog_frames_v3-p1", "heed_vlog_frames_v2-p0"],
                  "video": ["a", "b"], "sealed": ["True", "False"]}).to_csv(sl, index=False)
    monkeypatch.setenv("HEED_SEALED", str(sl))
    v = m.vlog_trees(hits)
    assert len(v) == 4 and "heed_vlog_frames_v3-p1" not in set(v["channel"])


def test_reads_all_trees_and_keeps_ids_unique(tmp_path, monkeypatch):
    monkeypatch.setenv("HEED_SEALED", str(tmp_path / "none.csv"))
    pd.DataFrame({"source": [], "group": [], "video": [], "sealed": []}).to_csv(tmp_path / "none.csv", index=False)
    cols = ["file", "video", "channel", "subject_is_driver", "t", "label", "conf", "moving", "kind"]
    for name, n in (("heed_vlog_frames_v2", 3), ("heed_vlog_frames_v3", 2)):
        d = tmp_path / name; d.mkdir()
        pd.DataFrame([[f"f/{i:06d}.jpg", "0012", f"{name}-p{i}", "yes", 1.5, "c0", "high", "y", "dense"]
                      for i in range(n)], columns=cols).to_csv(d / "labels.csv", index=False)
    hits = [str(tmp_path / "heed_vlog_frames_v3" / "labels.csv"), str(tmp_path / "heed_vlog_frames_v2" / "labels.csv")]
    v = _load().vlog_trees(hits)
    assert len(v) == 5 and v["file"].is_unique
    assert v["file"].iloc[0] == "f/000000.jpg"                          # first tree (sorted) keeps its ids
    assert (v["file"].iloc[3:] == ["heed_vlog_frames_v3/f/000000.jpg", "heed_vlog_frames_v3/f/000001.jpg"]).all()
    assert all(pathlib.Path(p).parent.parent.name.startswith("heed_vlog_frames_v") for p in v["path"])
    assert v["path"].iloc[3].replace("\\", "/").endswith("heed_vlog_frames_v3/f/000000.jpg")
    assert v["video"].iloc[0] == "0012"                                 # video ids stay strings
