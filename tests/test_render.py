from ddd.render import schedule, session_hello


def frames(n, fps, t0=0.0):
    return [{"i": k, "t": round(t0 + k / fps, 5), "src_frame": k} for k in range(n)]


def test_every_frame_once_in_order_at_its_time():
    fs = frames(90, 30)
    before, steps = schedule(fs, 0.0, 3.0, 60)
    assert before == [] and len(steps) == 180
    shown = [f["i"] for _, _, due in steps for f in due]
    assert shown == list(range(90))
    for n, t, due in steps:
        assert abs(t - n / 60) < 1e-12
        for f in due:
            assert f["t"] <= t + 1e-4 and f["t"] > t - 1 / 60 or n == 0   # due at the first output frame at or after its t
    assert [len(d) for _, _, d in steps[:6]] == [1, 0, 1, 0, 1, 0]   # 30 fps source on 60 fps output: each frame twice


def test_start_mid_session():
    fs = frames(300, 25)
    before, steps = schedule(fs, 2.0, 4.0, 60)
    assert [f["i"] for f in before] == list(range(50))   # history for hello: frames before the one on screen at start
    assert [f["i"] for f in steps[0][2]] == [50]         # t = 2.0 exactly is on screen at n = 0
    assert len(steps) == 120
    assert [f["i"] for _, _, d in steps for f in d] == list(range(50, 100))


def test_source_faster_than_output_delivers_all():
    _, steps = schedule(frames(240, 120), 0.0, 2.0, 60)
    assert sum(len(d) for _, _, d in steps) == 239   # the last frame (t = 1.9917) is after the last output frame (1.9833)
    assert all(len(d) == 2 for _, _, d in steps[1:])


def test_hello_from_pre_crop_session():
    s = {"model": {"model": "m", "labels": ["a"] * 10}, "smoothing": {"tau": 0.6},
         "source": {"name": "x.mp4", "kind": "file", "fps": 30, "width": 1920, "height": 1080}}
    h = session_hello(s)
    assert h["crop"]["mode"] == "none" and h["crop"]["cropped"] is False and h["standin"] is False
    assert h["config"]["timeline_seconds"] == 60


def test_hello_carries_what_the_page_keeps_off_screen():
    # the page reads "Watching" for state -1 from model.alert_threshold, and shows the model name (display_name when
    # present) only in its tooltip or with ?debug=1, so all of it must reach the hello unchanged
    meta = {"model": "vit (frozen) + linear probe", "display_name": "Heed v20", "alert_threshold": 0.9,
            "labels": ["Attentive", "On the phone"], "classes": ["attentive", "phone"]}
    s = {"model": meta, "smoothing": {"tau": 0.6},
         "source": {"name": "car1_phone.mp4", "kind": "file", "fps": 10, "width": 1080, "height": 1080}}
    h = session_hello(s)
    assert h["model"]["alert_threshold"] == 0.9 and h["model"]["display_name"] == "Heed v20"
    assert h["model"]["model"] == meta["model"] and h["source"]["name"] == "car1_phone.mp4"


def test_find_chrome(monkeypatch, tmp_path):
    import pytest
    from ddd import render
    monkeypatch.setenv("DDD_CHROME", "/opt/my/chrome")
    assert render.find_chrome() == "/opt/my/chrome"
    monkeypatch.delenv("DDD_CHROME")
    monkeypatch.setattr(render.shutil, "which", lambda n: "/usr/bin/chromium" if n == "chromium" else None)
    assert render.find_chrome() == "/usr/bin/chromium"
    monkeypatch.setattr(render.shutil, "which", lambda n: None)
    exe = tmp_path / "chrome.exe"
    exe.write_text("")
    monkeypatch.setattr(render, "CHROME_PATHS", (str(tmp_path / "missing"), str(exe)))
    assert render.find_chrome() == str(exe)
    monkeypatch.setattr(render, "CHROME_PATHS", ())
    with pytest.raises(FileNotFoundError, match="DDD_CHROME"):
        render.find_chrome()
