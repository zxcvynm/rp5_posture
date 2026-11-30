import numpy as np
import pytest

from posture.yolo_pose import decode, largest_person, letterbox, nms, preprocess


def test_letterbox_landscape_frame():
    img = np.zeros((480, 640, 3), np.uint8)
    out, info = letterbox(img, 320)
    assert out.shape == (320, 320, 3)
    assert info.scale == pytest.approx(0.5)
    assert (info.pad_x, info.pad_y) == (0, 40)
    assert out[0, 0].tolist() == [114, 114, 114]  # padding colour


def test_letterbox_odd_padding_still_square():
    out, _ = letterbox(np.zeros((333, 500, 3), np.uint8), 320)
    assert out.shape == (320, 320, 3)


def test_preprocess_tensor_layout():
    img = np.zeros((480, 640, 3), np.uint8)
    img[..., 2] = 255  # pure red in BGR
    x, _ = preprocess(img, 320)
    assert x.shape == (1, 3, 320, 320) and x.dtype == np.float32
    assert x[0, 0, 160, 160] == pytest.approx(1.0)  # R channel first
    assert x[0, 2, 160, 160] == pytest.approx(0.0)


def test_nms_drops_overlap_keeps_separate():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], np.float32)
    scores = np.array([0.9, 0.8, 0.7], np.float32)
    assert nms(boxes, scores, 0.5).tolist() == [0, 2]


def _anchor(cx, cy, w, h, score, kx, ky):
    kp = np.array([(kx + i, ky + i, 0.8) for i in range(17)], np.float32).reshape(-1)
    return np.concatenate([[cx, cy, w, h, score], kp]).astype(np.float32)


def test_decode_maps_back_to_original_pixels():
    _, info = letterbox(np.zeros((480, 640, 3), np.uint8), 320)
    anchors = [
        _anchor(160, 160, 100, 200, 0.9, 160, 100),
        _anchor(162, 161, 100, 200, 0.8, 160, 100),  # duplicate -> NMS
        _anchor(100, 100, 20, 20, 0.1, 0, 0),  # below threshold
    ]
    output = np.stack(anchors, axis=1)[None]  # (1, 56, 3)
    dets = decode(output, info, conf_thres=0.25)
    assert len(dets) == 1
    d = dets[0]
    assert d.score == pytest.approx(0.9)
    np.testing.assert_allclose(d.box, [220, 40, 420, 440], atol=1e-3)
    assert d.keypoints.shape == (17, 3)
    np.testing.assert_allclose(d.keypoints[0], [320, 120, 0.8], atol=1e-3)
    np.testing.assert_allclose(d.keypoints[16, :2], [352, 152], atol=1e-3)


def test_decode_empty_and_largest_person():
    _, info = letterbox(np.zeros((480, 640, 3), np.uint8), 320)
    assert decode(np.zeros((1, 56, 10), np.float32), info) == []
    assert largest_person([]) is None
