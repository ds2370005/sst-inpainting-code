# 役割: RGBの往復輸送の向き、物体画素の遮断、既知画素の保持を確認する。
import numpy as np
import pytest
pytest.importorskip('cv2')
from visualize.validate_flamingo_dfc import transport_rgb


def test_past_and_future_transport_and_known_pixels():
    y, x = np.indices((16, 16))
    images = np.stack([np.repeat((x-i+40)[..., None], 3, axis=-1) for i in range(3)]).astype(np.uint8)
    valid = np.ones((3, 16, 16), bool)
    valid[1, 5, 5] = False
    f = np.zeros((2, 2, 16, 16), np.float32)
    f[:, 0] = 1
    result, count = transport_rgb(images, valid, f, -f, 1, 1, .01)
    assert count[5, 5] == 2
    np.testing.assert_array_equal(result[5, 5], images[1, 5, 5])
    np.testing.assert_array_equal(result[valid[1]], images[1][valid[1]])
    other = images.copy()
    other[1, 5, 5] = 255
    np.testing.assert_array_equal(result, transport_rgb(other, valid, f, -f, 1, 1, .01)[0])


def test_hidden_sources_and_inconsistent_flows_are_rejected():
    images = np.ones((3, 16, 16, 3), np.uint8)*99
    valid = np.zeros((3, 16, 16), bool)
    f = np.zeros((2, 2, 16, 16), np.float32)
    result, count = transport_rgb(images, valid, f, f, 1)
    assert not count.any()
    assert (result == 160).all()
    valid[:] = True
    valid[1] = False
    f[:, 0] = 2
    _, count = transport_rgb(images, valid, f, f, 1, threshold=.1)
    assert not count.any()
