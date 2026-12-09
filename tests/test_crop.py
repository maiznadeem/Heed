import numpy as np
import pytest

from ddd.config import CropConfig
from ddd.model import preprocess


@pytest.mark.parametrize("x,want", [(0.0, (0, 0, 1440, 1080)), (0.5, (240, 0, 1440, 1080)), (1.0, (480, 0, 1440, 1080)),
                                    (0.25, (120, 0, 1440, 1080))])
def test_rect_16_9(x, want):
    assert CropConfig(x=x).rect(1920, 1080) == want


def test_rect_other_sizes():
    assert CropConfig().rect(2048, 1080) == (304, 0, 1440, 1080)
    assert CropConfig().rect(1280, 720) == (160, 0, 960, 720)
    assert CropConfig().rect(1281, 720) == (160, 0, 960, 720)   # rounds, stays inside the frame
    for w, h in [(640, 480), (480, 640), (1000, 1000)]:          # 4:3 or narrower: not cropped
        assert CropConfig().rect(w, h) == (0, 0, w, h)
    assert CropConfig(mode="none").rect(1920, 1080) == (0, 0, 1920, 1080)


def test_rect_always_inside_and_4_3():
    for w in range(1000, 3000, 37):
        for x in (0, 0.13, 0.5, 0.77, 1):
            cx, cy, cw, ch = CropConfig(x=x).rect(w, 720)
            assert 0 <= cx and cx + cw <= w and (cy, ch) == (0, 720) and cw == 960


def test_validation():
    with pytest.raises(ValueError):
        CropConfig(x=1.2)
    with pytest.raises(ValueError):
        CropConfig(mode="16:9")


def test_describe():
    d = CropConfig(x=0.5).describe(1920, 1080)
    assert d == {"mode": "4:3", "crop_x": 0.5, "rect": [240, 0, 1440, 1080], "source_size": [1920, 1080], "cropped": True}
    assert CropConfig().describe(640, 480)["cropped"] is False


def test_preprocess_crops_before_squash():
    # three vertical bands: red | green (the centre 4:3) | blue. A centre crop sees only green.
    frame = np.zeros((90, 160, 3), np.uint8)
    frame[:, :20, 2] = 255
    frame[:, 20:140, 1] = 255
    frame[:, 140:, 0] = 255
    x = preprocess(frame, 32, CropConfig())
    assert x[0, 1].min() == 255 and x[0, 0].max() == 0 and x[0, 2].max() == 0
    # crop_x = 0 starts at the left edge: red is in view on the left, blue is not
    x = preprocess(frame, 32, CropConfig(x=0.0))
    assert x[0, 0, :, 0].mean() > 250 and x[0, 2].max() == 0
    # mode none = the old full-frame squash: all three colours present
    x = preprocess(frame, 32, CropConfig(mode="none"))
    assert x[0, 0, :, 0].mean() > 250 and x[0, 2, :, -1].mean() > 250


def test_preprocess_equals_manual_crop_then_squash():
    from PIL import Image
    frame = np.random.default_rng(2).integers(0, 256, (108, 192, 3), dtype=np.uint8)
    want = np.asarray(Image.fromarray(frame[:, 24:168, ::-1]).resize((64, 64), Image.BILINEAR), np.float32)
    np.testing.assert_array_equal(preprocess(frame, 64, CropConfig())[0].transpose(1, 2, 0), want)


@pytest.mark.parametrize("value, cpu_only", [("cpu", True), ("CPU", True), (" Cpu ", True), ("", False), ("dml", False)])
def test_provider_env_is_case_insensitive(monkeypatch, value, cpu_only):
    import importlib.util
    import ddd.config
    monkeypatch.setenv("DDD_PROVIDER", value)
    spec = importlib.util.spec_from_file_location("config_copy", ddd.config.__file__)   # a fresh copy, not a reload
    cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg)
    assert (cfg.PREFERRED == ["CPUExecutionProvider"]) is cpu_only
