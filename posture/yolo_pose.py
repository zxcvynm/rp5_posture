"""YOLO pose model I/O shared by the quantization tools and the Pi app.

The ONNX graph Ultralytics exports for YOLO11-pose has one input ``images``
of shape (1, 3, S, S), RGB scaled to [0, 1], and one output of shape
(1, 5 + 3K, N). For each of the N anchors it holds box centre x, centre y,
width, height and the person score, then x, y and visibility for each of the
K keypoints. All coordinates are pixels of the letterboxed S x S input.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

NUM_KEYPOINTS = 17
PAD_COLOR = (114, 114, 114)


@dataclass
class LetterboxInfo:
    """How an image was resized and padded, so outputs can be mapped back."""

    scale: float
    pad_x: int
    pad_y: int
    orig_w: int
    orig_h: int


@dataclass
class Detection:
    box: np.ndarray  # (4,) x1, y1, x2, y2 in original image pixels
    score: float
    keypoints: np.ndarray  # (K, 3) x, y, visibility in original image pixels

    @property
    def area(self) -> float:
        w = max(float(self.box[2] - self.box[0]), 0.0)
        h = max(float(self.box[3] - self.box[1]), 0.0)
        return w * h


def letterbox(image: np.ndarray, size: int) -> Tuple[np.ndarray, LetterboxInfo]:
    """Resize keeping aspect ratio and pad to size x size, same as Ultralytics."""
    h, w = image.shape[:2]
    scale = min(size / h, size / w)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    if (new_w, new_h) != (w, h):
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    dw, dh = (size - new_w) / 2, (size - new_h) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    image = cv2.copyMakeBorder(image, top, bottom, left, right,
                               cv2.BORDER_CONSTANT, value=PAD_COLOR)
    return image, LetterboxInfo(scale, left, top, w, h)


def preprocess(image_bgr: np.ndarray, size: int) -> Tuple[np.ndarray, LetterboxInfo]:
    """BGR image -> (1, 3, size, size) float32 RGB tensor in [0, 1]."""
    padded, info = letterbox(image_bgr, size)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    tensor = rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(tensor), info


def xywh2xyxy(boxes: np.ndarray) -> np.ndarray:
    out = np.empty_like(boxes)
    half_w, half_h = boxes[:, 2] / 2, boxes[:, 3] / 2
    out[:, 0] = boxes[:, 0] - half_w
    out[:, 1] = boxes[:, 1] - half_h
    out[:, 2] = boxes[:, 0] + half_w
    out[:, 3] = boxes[:, 1] + half_h
    return out


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thres: float) -> np.ndarray:
    """Greedy non-maximum suppression. Returns kept indices, best first."""
    x1, y1, x2, y2 = boxes.T
    areas = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    order = np.argsort(-scores)
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        iw = np.clip(np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0, None)
        ih = np.clip(np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0, None)
        inter = iw * ih
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_thres]
    return np.asarray(keep, dtype=np.int64)


def _to_original(xy: np.ndarray, info: LetterboxInfo) -> np.ndarray:
    """Map (..., 2) letterboxed pixel coordinates back to the original image."""
    out = np.array(xy, dtype=np.float32, copy=True)
    out[..., 0] = np.clip((out[..., 0] - info.pad_x) / info.scale, 0, info.orig_w)
    out[..., 1] = np.clip((out[..., 1] - info.pad_y) / info.scale, 0, info.orig_h)
    return out


def decode(output: np.ndarray, info: LetterboxInfo, conf_thres: float = 0.25,
           iou_thres: float = 0.7, max_det: int = 300,
           max_candidates: int = 30000) -> List[Detection]:
    """Turn the raw (1, 5 + 3K, N) model output into detections in original pixels."""
    pred = np.asarray(output)
    if pred.ndim == 3:
        pred = pred[0]
    pred = pred.T  # (N, 5 + 3K)
    scores = pred[:, 4]
    mask = scores > conf_thres
    pred, scores = pred[mask], scores[mask]
    if pred.shape[0] == 0:
        return []
    if pred.shape[0] > max_candidates:
        top = np.argsort(-scores)[:max_candidates]
        pred, scores = pred[top], scores[top]

    boxes = xywh2xyxy(pred[:, :4])
    keep = nms(boxes, scores, iou_thres)[:max_det]
    boxes = _to_original(boxes[keep].reshape(-1, 2, 2), info).reshape(-1, 4)
    kpts = pred[keep, 5:].reshape(len(keep), -1, 3).astype(np.float32)
    kpts[..., :2] = _to_original(kpts[..., :2], info)
    return [Detection(b, float(s), k) for b, s, k in zip(boxes, scores[keep], kpts)]


def largest_person(detections: Sequence[Detection]) -> Optional[Detection]:
    """The person closest to the camera, approximated by the biggest box."""
    return max(detections, key=lambda d: d.area, default=None)


class YoloPoseOnnx:
    """CPU ONNX Runtime wrapper for an exported (FP32 or INT8) YOLO pose model."""

    def __init__(self, model_path, threads: Optional[int] = None, spin: bool = True):
        """spin=False stops idle worker threads from busy-waiting between runs.
        Keep it True for benchmarks; set it False for a camera loop that waits
        for frames, where spinning only burns CPU and heats the Pi."""
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads:
            opts.intra_op_num_threads = threads
        if not spin:
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        if not isinstance(inp.shape[2], int):
            raise ValueError("dynamic input size is not supported; export with a fixed imgsz")
        self.imgsz = int(inp.shape[2])

    def infer_raw(self, tensor: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input_name: tensor})[0]

    def __call__(self, image_bgr: np.ndarray, conf_thres: float = 0.25,
                 iou_thres: float = 0.7, max_det: int = 300) -> List[Detection]:
        tensor, info = preprocess(image_bgr, self.imgsz)
        return decode(self.infer_raw(tensor), info, conf_thres, iou_thres, max_det)
