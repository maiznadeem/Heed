import numpy as np

from ddd.model import preprocess, softmax


def test_shape_dtype_range():
    frame = np.random.default_rng(0).integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    x = preprocess(frame, 224)
    assert x.shape == (1, 3, 224, 224)
    assert x.dtype == np.float32
    assert x.min() >= 0 and x.max() <= 255 and x.max() > 1   # 0..255, not normalised
    assert x.flags["C_CONTIGUOUS"]


def test_rgb_order():
    frame = np.zeros((100, 100, 3), np.uint8)
    frame[..., 0] = 10   # B
    frame[..., 1] = 20   # G
    frame[..., 2] = 200  # R
    x = preprocess(frame, 32)
    assert np.allclose(x[0, 0], 200) and np.allclose(x[0, 1], 20) and np.allclose(x[0, 2], 10)


def test_squash_not_crop():
    # left half red, right half blue on a very wide frame: squash keeps both halves, a centre crop would not
    frame = np.zeros((100, 400, 3), np.uint8)
    frame[:, :200, 2] = 255
    frame[:, 200:, 0] = 255
    x = preprocess(frame, 64)
    assert x[0, 0, :, :28].mean() > 250 and x[0, 2, :, :28].mean() < 5     # left quarter: red
    assert x[0, 2, :, 36:].mean() > 250 and x[0, 0, :, 36:].mean() < 5     # right quarter: blue
    # top and bottom rows are image content too (no letterbox bars)
    assert x[0, 0, 0, :28].mean() > 250 and x[0, 0, -1, :28].mean() > 250


def test_bilinear_matches_pillow():
    from PIL import Image
    frame = np.random.default_rng(1).integers(0, 256, (300, 500, 3), dtype=np.uint8)
    want = np.asarray(Image.fromarray(frame[..., ::-1]).resize((224, 224), Image.BILINEAR), np.float32)
    np.testing.assert_array_equal(preprocess(frame, 224)[0].transpose(1, 2, 0), want)


def test_softmax_temperature():
    z = np.array([1.0, 2.0, 3.0])
    p = softmax(z)
    assert p.sum() == np.float64(1.0) or abs(p.sum() - 1) < 1e-12
    np.testing.assert_allclose(p, np.exp(z) / np.exp(z).sum())
    hot = softmax(z, 2.0)
    assert hot.max() < p.max()
