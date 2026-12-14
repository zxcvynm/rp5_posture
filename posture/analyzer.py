"""Judge sitting posture from COCO-17 body keypoints.

Two camera placements are supported:

* front: webcam on the desk or monitor, facing the user (the usual setup).
  Checked without calibration: shoulder tilt, head tilt, and sideways torso
  lean when the hips are visible. Checked only after calibration, against an
  upright baseline: the head dropping toward the shoulders (forward head or
  looking down) and leaning in toward the screen.
* side: camera to the user's left or right.
  Checked without calibration: forward head (ear ahead of the shoulder) and
  slouching (shoulder ahead of the hip).

Keypoints are image pixels with y pointing down, as (17, 3) rows of x, y and
confidence. This module only needs numpy, so it can be tested anywhere.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence

import numpy as np

# COCO-17 keypoint order used by YOLO pose models.
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SHOULDER, R_SHOULDER = 5, 6
L_HIP, R_HIP = 11, 12


class Issue(str, Enum):
    FORWARD_HEAD = "forward_head"
    SLOUCHING = "slouching"
    SHOULDER_TILT = "shoulder_tilt"
    HEAD_TILT = "head_tilt"
    TORSO_LEAN = "torso_lean"
    TOO_CLOSE = "too_close"


MESSAGES_KO = {
    Issue.FORWARD_HEAD: "고개가 앞으로 나와 있어요. 턱을 당기고 귀를 어깨 위로 맞춰 주세요.",
    Issue.SLOUCHING: "등이 굽었어요. 허리를 펴고 앉아 주세요.",
    Issue.SHOULDER_TILT: "어깨가 한쪽으로 기울었어요. 양쪽 어깨 높이를 맞춰 주세요.",
    Issue.HEAD_TILT: "고개가 옆으로 기울었어요. 머리를 똑바로 세워 주세요.",
    Issue.TORSO_LEAN: "상체가 한쪽으로 기울었어요. 몸을 똑바로 세워 주세요.",
    Issue.TOO_CLOSE: "화면에 너무 가까워요. 조금 뒤로 앉아 주세요.",
}

# Used on screens without a Korean font.
MESSAGES_EN = {
    Issue.FORWARD_HEAD: "Head is forward. Tuck your chin in.",
    Issue.SLOUCHING: "You are slouching. Sit up straight.",
    Issue.SHOULDER_TILT: "Shoulders are uneven. Level them.",
    Issue.HEAD_TILT: "Head is tilted. Hold it straight.",
    Issue.TORSO_LEAN: "Leaning to one side. Sit upright.",
    Issue.TOO_CLOSE: "Too close to the screen. Sit back.",
}


@dataclass
class Thresholds:
    min_keypoint_conf: float = 0.5
    # Front view, absolute, in degrees from horizontal / vertical.
    shoulder_tilt_deg: float = 6.0  # upright at a desk measured 0-2 deg
    head_tilt_deg: float = 8.0  # upright measured 0-6 deg
    torso_lean_deg: float = 8.0
    # Front view, relative to the calibrated baseline.
    neck_drop_ratio: float = 0.85  # neck height / baseline below this -> forward head
    too_close_ratio: float = 1.15  # shoulder width / baseline above this -> too close
    # Side view, degrees from vertical, positive = toward the direction faced.
    forward_head_deg: float = 25.0
    slouch_deg: float = 15.0  # measured on a Pi 5 session: upright 2-10 deg, slouched 13-29 deg
    # Auto view: shoulder width / neck height at or above this means front view.
    front_view_min_ratio: float = 1.0


@dataclass
class PostureResult:
    view: str  # "front", "side" or "unknown"
    issues: List[Issue] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)

    @property
    def good(self) -> bool:
        return self.view != "unknown" and not self.issues

    def messages(self, table: Optional[Dict[Issue, str]] = None) -> List[str]:
        table = MESSAGES_KO if table is None else table
        return [table[i] for i in self.issues]


@dataclass
class Baseline:
    """Upright front-view reference measured while the user sits straight."""

    neck_ratio: float  # (shoulder line y - head y) / shoulder width
    shoulder_width: float  # pixels

    @classmethod
    def from_results(cls, results: Sequence[PostureResult]) -> "Baseline":
        usable = [r.metrics for r in results
                  if r.view == "front" and "neck_ratio" in r.metrics]
        if not usable:
            raise ValueError("no usable front-view frames to calibrate from")
        return cls(
            neck_ratio=float(np.median([m["neck_ratio"] for m in usable])),
            shoulder_width=float(np.median([m["shoulder_width"] for m in usable])),
        )


def _angle_from_vertical(top: np.ndarray, bottom: np.ndarray, facing: int) -> float:
    """Angle of the bottom->top segment from straight up, in degrees.

    Positive when the top point is ahead of the bottom point in the direction
    ``facing`` (+1 = image right, -1 = image left).
    """
    dx = float(top[0] - bottom[0]) * facing
    dy = float(bottom[1] - top[1])  # positive when top is above bottom
    return math.degrees(math.atan2(dx, dy))


def _tilt_from_horizontal(a: np.ndarray, b: np.ndarray) -> float:
    """Unsigned angle in degrees between segment a-b and the horizontal."""
    return math.degrees(math.atan2(abs(float(a[1] - b[1])), abs(float(a[0] - b[0]))))


class PostureAnalyzer:
    def __init__(self, view: str = "auto", thresholds: Optional[Thresholds] = None,
                 baseline: Optional[Baseline] = None):
        if view not in ("auto", "front", "side"):
            raise ValueError(f"view must be auto, front or side, got {view!r}")
        self.view = view
        self.t = thresholds or Thresholds()
        self.baseline = baseline

    # -- helpers -----------------------------------------------------------
    def _ok(self, k: np.ndarray, *idx: int) -> bool:
        return all(k[i, 2] >= self.t.min_keypoint_conf for i in idx)

    def _mean(self, k: np.ndarray, *idx: int) -> Optional[np.ndarray]:
        """Mean of the listed points if all are visible, else None."""
        return k[list(idx), :2].mean(axis=0) if self._ok(k, *idx) else None

    def _head_point(self, k: np.ndarray) -> Optional[np.ndarray]:
        for group in ((L_EAR, R_EAR), (L_EYE, R_EYE), (NOSE,)):
            p = self._mean(k, *group)
            if p is not None:
                return p
        return None

    # -- public ------------------------------------------------------------
    def faces_camera(self, keypoints) -> bool:
        """Both eyes visible with the nose between them: looking at the camera.
        Calibration only uses such frames, so turning away does not spoil it."""
        k = np.asarray(keypoints, dtype=np.float64).reshape(-1, 3)
        if not self._ok(k, L_EYE, R_EYE, NOSE, L_SHOULDER, R_SHOULDER):
            return False
        lo, hi = sorted((k[L_EYE, 0], k[R_EYE, 0]))
        return lo < k[NOSE, 0] < hi

    def detect_view(self, k: np.ndarray) -> str:
        both = self._ok(k, L_SHOULDER, R_SHOULDER)
        if not both:
            return "side" if self._ok(k, L_SHOULDER) or self._ok(k, R_SHOULDER) else "unknown"
        head = self._head_point(k)
        if head is None:
            return "front"
        width = abs(float(k[L_SHOULDER, 0] - k[R_SHOULDER, 0]))
        neck = float((k[L_SHOULDER, 1] + k[R_SHOULDER, 1]) / 2 - head[1])
        if neck <= 0:
            return "front"
        return "front" if width / neck >= self.t.front_view_min_ratio else "side"

    def analyze(self, keypoints) -> PostureResult:
        k = np.asarray(keypoints, dtype=np.float64).reshape(-1, 3)
        if k.shape[0] != 17:
            raise ValueError(f"expected 17 COCO keypoints, got {k.shape[0]}")
        view = self.detect_view(k) if self.view == "auto" else self.view
        if view == "front":
            return self._front(k)
        if view == "side":
            return self._side(k)
        return PostureResult(view="unknown")

    # -- front view --------------------------------------------------------
    def _front(self, k: np.ndarray) -> PostureResult:
        t, res = self.t, PostureResult(view="front")
        if not self._ok(k, L_SHOULDER, R_SHOULDER):
            return res
        ls, rs = k[L_SHOULDER, :2], k[R_SHOULDER, :2]
        shoulder_mid = (ls + rs) / 2
        width = float(np.hypot(*(ls - rs)))
        m = res.metrics
        m["shoulder_width"] = width
        m["shoulder_tilt"] = _tilt_from_horizontal(ls, rs)
        if m["shoulder_tilt"] > t.shoulder_tilt_deg:
            res.issues.append(Issue.SHOULDER_TILT)

        for a, b in ((L_EAR, R_EAR), (L_EYE, R_EYE)):
            if self._ok(k, a, b):
                m["head_tilt"] = _tilt_from_horizontal(k[a, :2], k[b, :2])
                if m["head_tilt"] > t.head_tilt_deg:
                    res.issues.append(Issue.HEAD_TILT)
                break

        hip_mid = self._mean(k, L_HIP, R_HIP)
        if hip_mid is not None:
            m["torso_lean"] = abs(_angle_from_vertical(shoulder_mid, hip_mid, 1))
            if m["torso_lean"] > t.torso_lean_deg:
                res.issues.append(Issue.TORSO_LEAN)

        head = self._head_point(k)
        if head is not None and width > 0:
            m["neck_ratio"] = float(shoulder_mid[1] - head[1]) / width

        base = self.baseline
        if base is not None:
            if "neck_ratio" in m and base.neck_ratio > 0:
                m["neck_ratio_rel"] = m["neck_ratio"] / base.neck_ratio
                if m["neck_ratio_rel"] < t.neck_drop_ratio:
                    res.issues.append(Issue.FORWARD_HEAD)
            if base.shoulder_width > 0:
                m["shoulder_width_rel"] = width / base.shoulder_width
                if m["shoulder_width_rel"] > t.too_close_ratio:
                    res.issues.append(Issue.TOO_CLOSE)
        return res

    # -- side view ---------------------------------------------------------
    def _side(self, k: np.ndarray) -> PostureResult:
        t, res = self.t, PostureResult(view="side")
        sides = ((L_EAR, L_SHOULDER, L_HIP, L_EYE), (R_EAR, R_SHOULDER, R_HIP, R_EYE))
        ear, sh, hip, eye = max(sides, key=lambda s: float(k[list(s[:3]), 2].sum()))

        # Which way the person faces: the nose (or eye) sits ahead of the ear.
        facing = 0
        if self._ok(k, ear):
            for front_idx in (NOSE, eye):
                if self._ok(k, front_idx):
                    facing = 1 if k[front_idx, 0] >= k[ear, 0] else -1
                    break
        m = res.metrics
        m["facing"] = float(facing)

        def angle(top: int, bottom: int) -> float:
            a = _angle_from_vertical(k[top, :2], k[bottom, :2], facing or 1)
            return a if facing else abs(a)  # direction unknown: any lean counts

        if self._ok(k, ear, sh):
            m["neck_angle"] = angle(ear, sh)
            if m["neck_angle"] > t.forward_head_deg:
                res.issues.append(Issue.FORWARD_HEAD)
        if self._ok(k, sh, hip):
            m["torso_angle"] = angle(sh, hip)
            if m["torso_angle"] > t.slouch_deg:
                res.issues.append(Issue.SLOUCHING)
        return res


class PostureMonitor:
    """Turns noisy per-frame results into stable alerts.

    An issue becomes active once it has been seen for ``alert_after`` seconds
    (brief dropouts shorter than ``clear_after`` do not reset the timer), and
    it clears after it has been absent for ``clear_after`` seconds.
    """

    def __init__(self, alert_after: float = 3.0, clear_after: float = 1.5):
        self.alert_after = alert_after
        self.clear_after = clear_after
        self._first_seen: Dict[Issue, float] = {}
        self._last_seen: Dict[Issue, float] = {}
        self._active: set = set()

    def update(self, result: Optional[PostureResult], now: float) -> List[Issue]:
        """Feed one frame's result (None if no person) and get the active alerts."""
        present = set(result.issues) if result is not None else set()
        for issue in present:
            self._first_seen.setdefault(issue, now)
            self._last_seen[issue] = now
        for issue in list(self._first_seen):
            if issue not in present and now - self._last_seen[issue] >= self.clear_after:
                del self._first_seen[issue], self._last_seen[issue]
                self._active.discard(issue)
        for issue, since in self._first_seen.items():
            if now - since >= self.alert_after:
                self._active.add(issue)
        return [i for i in Issue if i in self._active]
