import json

import pytest

from posture.coach import (DEFAULT_GOAL, OllamaCoach, check_feedback, clean_feedback,
                           coach_session, describe, target_goal)
from posture.session import SessionRecorder, load_goal, load_history, save_goal
from posture.visualize import TextRenderer

FRAMES = [  # (time, person present, active issues)
    (0, True, []),
    (1, True, ["forward_head"]),
    (3, True, ["forward_head"]),
    (4, True, []),
    (5, False, []),
    (6, True, ["forward_head"]),
    (7, True, ["forward_head", "shoulder_tilt"]),
    (8, True, []),
]


def record(tmp_path):
    rec = SessionRecorder(tmp_path)
    for t, present, active in FRAMES:
        rec.update(100.0 + t, present, active, "side" if present else None)
    return rec


def test_recorder_statistics(tmp_path):
    s = record(tmp_path).summary()
    assert s["present_sec"] == 7
    assert s["good_pct"] == round(100 * 2 / 7)
    assert list(s["issues"]) == ["forward_head", "shoulder_tilt"]  # worst first
    assert s["issues"]["forward_head"] == {"minutes": 0.1, "count": 2, "longest_sec": 3}
    assert s["issues"]["shoulder_tilt"]["count"] == 1
    assert s["view"] == "side"


def test_recorder_writes_log_and_history(tmp_path):
    rec = record(tmp_path)
    rec.finish({"feedback": "f"})
    events = [json.loads(l) for l in rec.log_path.read_text(encoding="utf-8").splitlines()]
    states = [e["state"] for e in events if "state" in e]
    assert states == ["good", "forward_head", "good", "no_person", "forward_head",
                      "forward_head,shoulder_tilt", "good"]
    assert events[-1]["summary"]["feedback"] == "f"
    assert load_history(tmp_path)[-1]["good_pct"] == 29


def test_goal_roundtrip(tmp_path):
    assert load_goal(tmp_path) is None
    save_goal(tmp_path, "목표", "rule")
    assert load_goal(tmp_path) == "목표"


BAD = {"duration_min": 25.0, "present_min": 23.5, "good_pct": 58,
       "issues": {"forward_head": {"minutes": 6.2, "count": 9, "longest_sec": 140}}}


def test_target_goal_uses_code_numbers():
    goal = target_goal(BAD)
    assert "70%" in goal and "4.3분" in goal and "거북목" in goal
    assert target_goal({"good_pct": None}) == DEFAULT_GOAL
    assert "94%" in target_goal({"good_pct": 94, "issues": {}})


def test_describe_lists_exact_numbers():
    text = describe(BAD)
    assert "58%" in text and "6.2분" in text and "9회" in text and "140초" in text


@pytest.mark.parametrize("raw, expected", [
    ("피드백: 좋아요. 계속하세요.", "좋아요. 계속하세요."),
    ("**피드백:**\n1. 첫 문장이에요.\n2. 둘째 문장이에요.", "첫 문장이에요. 둘째 문장이에요."),
    ("완성된 문장이에요. 잘리다 만 문장 목표", "완성된 문장이에요."),
    ("마침표 없이 끝나도 괜찮아요", "마침표 없이 끝나도 괜찮아요"),
])
def test_clean_feedback(raw, expected):
    assert clean_feedback(raw) == expected


FACTS = describe(BAD)


@pytest.mark.parametrize("feedback, ok", [
    ("바른 자세 비율이 58%였고 거북목이 9회, 총 6.2분 있었어요. 턱을 당겨 주세요.", True),
    ("측정 시간 25분 동안 바른 자세 비율이 58%였어요. 30분마다 자세를 확인해 보세요.", True),
    ("바른 자세 비율이 58%에서 95%로 올라갔어요. 아주 좋아요.", False),  # invented 95
    ("짧아요.", False),
    ("바른 자세 비율이 58%였어요. 继续保持 좋은 자세를 유지하세요.", False),
    ("Okay, let's see. The user wants feedback. \"바른 자세 비율이 58%였어요 거북목이 있었어요\"", False),
    ("거북목이 140초 지속된 9회, 어깨는 50초 지속된 50회 있었어요. 자세를 바로 해요.", False),  # 50회
    ("거북목이 9회 있었어요. 거북목 디스크가 생길 수 있으니 조심하세요.", False),  # medical
    ("거북목이 9회, 가장 길게 140초 이어졌어요. 30분마다 자세를 점검해 보세요.", True),
])
def test_check_feedback(feedback, ok):
    assert (check_feedback(feedback, FACTS) is None) == ok


def test_compare_previous_states_direction():
    from posture.coach import compare_previous

    assert "3%p 낮아짐" in compare_previous({"good_pct": 58}, {"good_pct": 61})
    assert "33%p 높아짐" in compare_previous({"good_pct": 94}, {"good_pct": 61})
    assert "없음" in compare_previous({"good_pct": 58}, None)
    assert compare_previous({"good_pct": None}, None) == ""


def test_no_trend_claims_without_previous_session():
    from posture.coach import compare_previous

    claim = "바른 자세 비율이 58%로 좋아졌어요. 턱을 살짝 당겨 주세요."
    first = describe(BAD) + compare_previous(BAD, None)
    assert "좋아졌" in check_feedback(claim, first)
    better = describe(BAD) + compare_previous(BAD, {"good_pct": 50})
    assert check_feedback("바른 자세 비율이 58%로 지난번 50%보다 좋아졌어요. 턱을 살짝 당겨 주세요.", better) is None
    worse = describe(BAD) + compare_previous(BAD, {"good_pct": 61})
    assert check_feedback("바른 자세 비율이 61%에서 58%로 좋아졌어요. 턱을 살짝 당겨 주세요.", worse) is not None
    assert check_feedback("바른 자세 비율이 61%에서 58%로 낮아졌어요. 턱을 살짝 당겨 주세요.", worse) is None


def test_trim_after_tip():
    from posture.coach import ISSUE_TIP, trim_after_tip

    tip = ISSUE_TIP["forward_head"]
    text = ("바른 자세 비율은 41%였어요. 모니터를 눈높이로 올리고 턱을 당기세요. "
            "이 방법으로 허리가 더 구부릴 수 없을 거예요.")
    assert trim_after_tip(text, tip) == "바른 자세 비율은 41%였어요. 모니터를 눈높이로 올리고 턱을 당기세요."
    assert trim_after_tip("하나. 둘. 셋. 넷.", tip) == "하나. 둘. 셋."


def test_advice_matches_worst_issue():
    from posture.coach import ISSUE_TIP, NO_ISSUE_TIP, advice

    assert ISSUE_TIP["forward_head"] in advice(BAD)
    assert NO_ISSUE_TIP in advice({"good_pct": 94, "issues": {}})


def test_coach_falls_back_to_rules_without_ollama():
    reply = coach_session(BAD, [], None)
    assert reply.source == "rule" and "58%" in reply.feedback and "4.3분" in reply.goal
    # Nothing listens on this port, so the LLM path must fall back too.
    assert not OllamaCoach("x", host="http://127.0.0.1:9").available()


def test_wrap_breaks_on_width():
    r = TextRenderer(None, 22)
    width = r.text_width("aaa bbb")
    assert r.wrap("aaa bbb ccc", width) == ["aaa bbb", "ccc"]
    assert all(r.text_width(l) <= width for l in r.wrap("x" * 40, width))
