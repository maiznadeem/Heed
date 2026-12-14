import math

import numpy as np
import pytest

from ddd.face import crop224, crop256, geometry, pose, square


def test_geometry_no_face():
    g = geometry(None, (480, 640, 3))
    assert g.dtype == np.float32 and g.tolist() == [0.0] * 12 + [1.0]


def test_geometry_values():
    L = np.array([[100, 100], [140, 100], [120, 120], [105, 140], [135, 140]], np.float32)   # right eye, left eye, nose, mouth
    g = geometry(((80, 70, 80, 100), 0.9, L), (480, 640, 3))
    want = [120 / 640, 120 / 480, 80 / 640, 100 / 480, 0.9, 0.0, 0.5, 0.0, 30 / 40, 0.5, 40 / 80, 0.0, 0.0]
    np.testing.assert_allclose(g, want, rtol=1e-6, atol=1e-7)


def test_square_crop_pads_black_outside_the_view():
    v = np.full((100, 200, 3), 200, np.uint8)
    c, n = square(v, (0, 0, 40, 50))              # side 1.6 x 50 = 80, centred on (20, 25): starts at (-20, -15)
    assert n == 80 and c.shape == (80, 80, 3)
    assert c[:15].max() == 0 and c[:, :20].max() == 0 and c[15:, 20:].min() == 200
    assert crop256(v, (50, 20, 40, 40)).shape == (256, 256, 3) and crop256(v, None) is None
    x = crop224(v, (50, 20, 40, 40))
    assert x.shape == (3, 224, 224) and x.dtype == np.float32 and crop224(v, None) is None


def test_pose_identity_and_yaw():
    assert pose(np.eye(4)) == pytest.approx((0.0, 0.0, 0.0))
    a = math.radians(30)
    R = np.eye(4)
    R[:3, :3] = [[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]
    assert pose(R)[0] == pytest.approx(30.0)


def test_face_tokens_need_mediapipe(tmp_path):
    pytest.importorskip("mediapipe")
    from ddd.face import FaceTokens
    with pytest.raises(Exception):
        FaceTokens(tmp_path / "yunet.onnx", tmp_path / "face_landmarker.task", tmp_path / "facex.onnx")
