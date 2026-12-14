import math

import numpy as np
import pytest

from posture.analyzer import (
    L_EAR, L_EYE, L_HIP, L_SHOULDER, NOSE, R_EAR, R_EYE, R_HIP, R_SHOULDER,
    Baseline, Issue, PostureAnalyzer, PostureMonitor,
)


def kpts(points, conf=0.9, low=None):
    """17x3 keypoints; unlisted joints get confidence 0, `low` joints get 0.1."""
    k = np.zeros((17, 3))
    for idx, (x, y) in points.items():
        k[idx] = (x, y, conf)
    for idx in low or ():
        k[idx, 2] = 0.1
    return k


# Front view: the person's left side appears on the image's right.
FRONT_UPRIGHT = {
    NOSE: (320, 160), L_EYE: (335, 140), R_EYE: (305, 140),
    L_EAR: (355, 150), R_EAR: (285, 150),
    L_SHOULDER: (400, 260), R_SHOULDER: (240, 260),
}


def tan(deg):
    return math.tan(math.radians(deg))


def scaled(points, s, cx=320, cy=260):
    return {i: (cx + (x - cx) * s, cy + (y - cy) * s) for i, (x, y) in points.items()}


def test_front_upright_is_good():
    r = PostureAnalyzer().analyze(kpts(FRONT_UPRIGHT))
    assert r.view == "front"
    assert r.issues == []
    assert r.good
    assert r.metrics["neck_ratio"] == pytest.approx(110 / 160)


def test_front_shoulder_tilt():
    pts = dict(FRONT_UPRIGHT)
    pts[L_SHOULDER] = (400, 260 + 160 * tan(20))
    r = PostureAnalyzer().analyze(kpts(pts))
    assert r.metrics["shoulder_tilt"] == pytest.approx(20, abs=0.5)
    assert Issue.SHOULDER_TILT in r.issues


def test_front_head_tilt():
    pts = dict(FRONT_UPRIGHT)
    pts[L_EAR] = (355, 150 + 70 * tan(28))
    r = PostureAnalyzer().analyze(kpts(pts))
    assert Issue.HEAD_TILT in r.issues
    assert Issue.SHOULDER_TILT not in r.issues


def test_front_sideways_torso_lean_needs_hips():
    pts = dict(FRONT_UPRIGHT)
    pts.update({L_HIP: (380 + 200 * tan(15), 460), R_HIP: (260 + 200 * tan(15), 460)})
    assert Issue.TORSO_LEAN in PostureAnalyzer().analyze(kpts(pts)).issues
    # Same pose with hips hidden behind the desk: nothing to judge the torso by.
    assert PostureAnalyzer().analyze(kpts(pts, low=[L_HIP, R_HIP])).issues == []


def test_front_relative_checks_need_baseline():
    dropped = dict(FRONT_UPRIGHT)
    for i in (NOSE, L_EYE, R_EYE, L_EAR, R_EAR):
        dropped[i] = (dropped[i][0], dropped[i][1] + 50)
    # Without calibration the head drop cannot be judged.
    assert PostureAnalyzer().analyze(kpts(dropped)).issues == []

    calib = [PostureAnalyzer().analyze(kpts(FRONT_UPRIGHT)) for _ in range(5)]
    analyzer = PostureAnalyzer(baseline=Baseline.from_results(calib))
    assert analyzer.analyze(kpts(FRONT_UPRIGHT)).issues == []
    r = analyzer.analyze(kpts(dropped))
    assert r.issues == [Issue.FORWARD_HEAD]
    assert r.metrics["neck_ratio_rel"] == pytest.approx(60 / 110)


def test_front_too_close_does_not_look_like_head_drop():
    base = Baseline(neck_ratio=110 / 160, shoulder_width=160)
    r = PostureAnalyzer(baseline=base).analyze(kpts(scaled(FRONT_UPRIGHT, 1.4)))
    assert r.issues == [Issue.TOO_CLOSE]


def test_baseline_needs_front_frames():
    with pytest.raises(ValueError):
        Baseline.from_results([])


# Side view, facing image-right: nose ahead of the ear, far-side joints hidden.
SIDE_UPRIGHT = {NOSE: (340, 160), L_EYE: (330, 145), L_EAR: (300, 150),
                L_SHOULDER: (300, 260), L_HIP: (300, 450)}
HIDDEN = [R_EAR, R_EYE, R_SHOULDER, R_HIP]


def mirror(points):
    return {i: (640 - x, y) for i, (x, y) in points.items()}


def test_side_upright_is_good():
    r = PostureAnalyzer().analyze(kpts(SIDE_UPRIGHT, low=HIDDEN))
    assert r.view == "side"
    assert r.issues == []
    assert r.metrics["facing"] == 1


def test_side_forward_head_both_directions():
    pts = dict(SIDE_UPRIGHT)
    pts[L_EAR] = (300 + 110 * tan(35), 150)
    pts[NOSE] = (420, 160)
    for p in (pts, mirror(pts)):
        r = PostureAnalyzer().analyze(kpts(p, low=HIDDEN))
        assert r.metrics["neck_angle"] == pytest.approx(35, abs=0.5)
        assert r.issues == [Issue.FORWARD_HEAD]


def test_side_slouch_but_not_leaning_back():
    fwd = dict(SIDE_UPRIGHT)
    lean = 190 * tan(30)
    for i in (NOSE, L_EYE, L_EAR, L_SHOULDER):
        fwd[i] = (fwd[i][0] + lean, fwd[i][1])
    r = PostureAnalyzer().analyze(kpts(fwd, low=HIDDEN))
    assert r.issues == [Issue.SLOUCHING]
    assert r.metrics["torso_angle"] == pytest.approx(30, abs=0.5)

    back = dict(SIDE_UPRIGHT)
    for i in (NOSE, L_EYE, L_EAR, L_SHOULDER):
        back[i] = (back[i][0] - lean, back[i][1])
    assert PostureAnalyzer().analyze(kpts(back, low=HIDDEN)).issues == []


def test_auto_view_with_overlapping_shoulders_is_side():
    pts = dict(SIDE_UPRIGHT)
    pts[R_SHOULDER] = (310, 262)  # far shoulder detected right behind the near one
    assert PostureAnalyzer().detect_view(kpts(pts)) == "side"


def test_no_shoulders_is_unknown():
    r = PostureAnalyzer().analyze(kpts({NOSE: (320, 160)}))
    assert r.view == "unknown" and not r.good


def test_wrong_keypoint_count():
    with pytest.raises(ValueError):
        PostureAnalyzer().analyze(np.zeros((5, 3)))


def test_monitor_needs_persistence_and_tolerates_flicker():
    from posture.analyzer import PostureResult

    bad = PostureResult(view="front", issues=[Issue.SHOULDER_TILT])
    good = PostureResult(view="front")
    mon = PostureMonitor(alert_after=3.0, clear_after=1.5)

    assert mon.update(bad, 0.0) == []
    assert mon.update(good, 1.0) == []  # brief flicker does not reset the timer
    assert mon.update(bad, 2.0) == []
    assert mon.update(bad, 3.0) == [Issue.SHOULDER_TILT]
    assert mon.update(good, 4.0) == [Issue.SHOULDER_TILT]  # absent 1.0 s < 1.5 s
    assert mon.update(None, 4.6) == []  # absent 1.6 s -> cleared
    assert mon.update(bad, 5.0) == []  # starts counting again from zero


def test_faces_camera():
    a = PostureAnalyzer()
    assert a.faces_camera(kpts(FRONT_UPRIGHT))
    assert not a.faces_camera(kpts(FRONT_UPRIGHT, low=[R_EYE]))  # turned away: one eye hidden
    profile = dict(FRONT_UPRIGHT)
    profile[NOSE] = (250, 160)  # nose outside the eyes
    assert not a.faces_camera(kpts(profile))
