"""Posture coach: turns session statistics into feedback with a small local LLM
served by Ollama (http://127.0.0.1:11434), plus a next goal computed in code.

Small models (0.6B-1.5B) invent numbers and drift from requested formats, so:
- all statistics and the next goal's targets are computed in code;
- the model only writes a two-sentence feedback, guided by one worked example;
- the advice is picked in code (one tip per problem) and the model rephrases it;
- every reply is checked: any number that is not in the measured data, Chinese
  characters, medical words, "better/worse than last time" in a first session,
  or a too-short answer rejects it. One retry at temperature 0, then
  rule-based text. The app never depends on the LLM being right.
"""
from __future__ import annotations

import json
import re
import time
import urllib.request
from dataclasses import dataclass
from typing import List, Optional, Tuple

ISSUE_KO = {
    "forward_head": "거북목(고개가 앞으로 나옴)",
    "slouching": "등 굽음",
    "shoulder_tilt": "어깨 기울어짐",
    "head_tilt": "고개 기울어짐",
    "torso_lean": "상체 기울어짐",
    "too_close": "화면에 너무 가까움",
}

SYSTEM_PROMPT = (
    "너는 책상에 앉아 일하는 사람의 자세를 도와주는 친절한 코치다. "
    "주어진 측정 결과만 근거로 말하고, 숫자를 바꾸거나 새로 만들지 마라. "
    "의학적 진단은 하지 마라. 반드시 한국어 존댓말로, 짧고 구체적으로 답하라."
)

DEFAULT_GOAL = "바른 자세 비율 80% 이상을 목표로 해 볼까요? 거북목이 느껴지면 턱을 살짝 당겨 주세요."

# Advice is picked in code and handed to the model; left alone, a 1.5B model
# makes up tips that have nothing to do with the measured problem.
ISSUE_TIP = {
    "forward_head": "모니터를 눈높이로 올리고 턱을 살짝 당겨 귀가 어깨 위에 오게 하기",
    "slouching": "엉덩이를 의자 안쪽 깊숙이 넣고 등을 등받이에 붙이기",
    "shoulder_tilt": "한쪽 팔걸이나 책상에 기대지 말고 양쪽 어깨 높이를 맞추기",
    "head_tilt": "고개를 기울이지 말고 화면 가운데를 정면으로 보기",
    "torso_lean": "한쪽으로 기대지 말고 양쪽 엉덩이에 체중을 고르게 싣기",
    "too_close": "의자를 조금 뒤로 빼서 화면과 팔 길이만큼 거리 두기",
}
NO_ISSUE_TIP = "지금 자세를 유지하면서 가끔 일어나 몸을 풀어 주기"

NO_PREVIOUS = "\n- 지난 세션 기록: 없음 (지난번과 비교하지 말 것)"

# One worked example: shows the length, tone and "only use the given numbers".
# It is a first session on purpose: the model copies the example's sentence
# pattern, and a comparison in the example turns into invented comparisons.
EXAMPLE_FACTS = ("- 측정 시간: 30.0분 (사람이 보인 시간 28.0분)\n- 바른 자세 비율: 75%\n"
                 "- 등 굽음: 총 5.0분, 6회, 가장 길게 90초 지속" + NO_PREVIOUS +
                 f"\n- 추천 조언: {ISSUE_TIP['slouching']}")
EXAMPLE_ANSWER = ("이번 세션의 바른 자세 비율은 75%였고, 등 굽음이 6회, 총 5.0분 있었어요. "
                  "허리가 구부정해질 때마다 엉덩이를 의자 안쪽 깊숙이 넣고 등을 등받이에 붙여 보세요.")
ASK = ("이 결과로 피드백을 2문장으로 써 주세요. 측정 결과에 있는 숫자만 쓰고, 두 번째 문장은 추천 조언으로 "
       "써 주세요. 제목이나 목록 없이 문장만 쓰세요.")
# Change words: only allowed when there is a previous session, and only in the measured direction.
BETTER_WORDS = ("좋아졌", "높아졌", "늘었", "늘어났", "올라갔", "상승", "개선됐", "개선되었", "향상됐", "향상되었")
WORSE_WORDS = ("나빠졌", "낮아졌", "줄었", "줄어들었", "떨어졌", "내려갔", "하락")
TREND_WORDS = BETTER_WORDS + WORSE_WORDS + ("지난번",)
# Numbers that are fine in advice even though they are not measurements.
GENERIC_NUMBERS = {"1", "2", "3", "5", "10", "15", "20", "30", "60"}
NUM_UNIT = re.compile(r"(\d+(?:\.\d+)?)\s*(%p|%|분|초|회)")
MEDICAL_WORDS = ("진단", "질환", "디스크", "치료", "병원", "통증")


def describe(summary: dict) -> str:
    """Session statistics as Korean bullet points with exact numbers."""
    lines = [f"- 측정 시간: {summary['duration_min']}분 (사람이 보인 시간 {summary['present_min']}분)"]
    if summary.get("good_pct") is not None:
        lines.append(f"- 바른 자세 비율: {summary['good_pct']}%")
    issues = summary.get("issues") or {}
    if issues:
        for name, v in issues.items():
            lines.append(f"- {ISSUE_KO.get(name, name)}: 총 {v['minutes']}분, {v['count']}회, "
                         f"가장 길게 {v['longest_sec']}초 지속")
    else:
        lines.append("- 감지된 자세 문제: 없음")
    return "\n".join(lines)


def compare_previous(summary: dict, prev: Optional[dict]) -> str:
    """The change since last session, stated outright so the model never has
    to work out the direction itself (small models get it backwards)."""
    now, before = summary.get("good_pct"), (prev or {}).get("good_pct")
    if now is None:
        return ""
    if before is None:
        return NO_PREVIOUS
    diff = now - before
    if diff > 0:
        trend = f"지난 세션보다 {diff}%p 높아짐(좋아짐)"
    elif diff < 0:
        trend = f"지난 세션보다 {-diff}%p 낮아짐(나빠짐)"
    else:
        trend = "지난 세션과 같음"
    return f"\n- 지난 세션 바른 자세 비율: {before}% → 이번 {now}%, {trend}"


def worst_issue(summary: dict) -> Optional[Tuple[str, dict]]:
    issues = summary.get("issues") or {}
    return next(iter(issues.items()), None)  # session.py sorts by time, worst first


def tip_for(summary: dict) -> str:
    worst = worst_issue(summary)
    return ISSUE_TIP.get(worst[0], NO_ISSUE_TIP) if worst else NO_ISSUE_TIP


def advice(summary: dict) -> str:
    """The tip for the worst problem, as a line for the facts given to the model."""
    return f"\n- 추천 조언: {tip_for(summary)}"


def target_goal(summary: dict) -> str:
    """The next session's goal, computed from this session's numbers."""
    good = summary.get("good_pct")
    worst = worst_issue(summary)
    if good is None:
        return DEFAULT_GOAL
    target = min(95, max(good + 10, 70))
    if worst is None:
        return f"이번처럼 문제없이 바른 자세 비율 {max(good, 90)}% 이상을 유지해 보세요."
    name, v = worst
    minutes = max(round(v["minutes"] * 0.7, 1), 0.5)
    return (f"바른 자세 비율 {target}% 이상, {ISSUE_KO.get(name, name)} 시간 {minutes}분 이하를 "
            f"목표로 해 보세요.")


def rule_based_feedback(summary: dict) -> str:
    good = summary.get("good_pct")
    worst = worst_issue(summary)
    head = f"이번 세션에서 바른 자세 비율은 {good}%였어요." if good is not None else "사람이 거의 보이지 않았어요."
    if worst is None:
        return head + " 자세 문제가 감지되지 않았어요. 지금처럼 유지해 주세요."
    name, v = worst
    return (head + f" 가장 많이 나온 문제는 {ISSUE_KO.get(name, name)}로, 총 {v['minutes']}분 동안 "
            f"{v['count']}번 나타났어요. 30분마다 한 번씩 자세를 점검해 보세요.")


def clean_feedback(text: str) -> str:
    """Strip labels, markdown and list markers; drop a trailing unfinished sentence."""
    text = text.replace("**", "")
    lines = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line)
        line = re.sub(r"^\s*피드백\s*[:：]\s*", "", line).strip()
        if line:
            lines.append(line)
    out = " ".join(" ".join(lines).split())
    ends = [m.end() for m in re.finditer(r"[.!?](?=\s|$)|[요다죠]\s*(?=$)", out)]
    return out[:ends[-1]].strip() if ends else out


def trim_after_tip(text: str, tip: str, max_sentences: int = 3) -> str:
    """End the feedback at the advice sentence; small models tend to add a
    made-up closing sentence after it."""
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text) if s]
    key = " ".join(tip.split()[:2])  # e.g. "모니터를 눈높이로"
    for i, s in enumerate(sentences):
        if key in s:
            return " ".join(sentences[:i + 1])
    return " ".join(sentences[:max_sentences])


def check_feedback(feedback: str, facts: str) -> Optional[str]:
    """None if the feedback is usable, else why it was rejected."""
    if len(feedback) < 15:
        return "too short"
    if re.search(r"[一-鿿]", feedback):
        return "contains Chinese characters"
    hangul = len(re.findall(r"[가-힣]", feedback))
    latin = len(re.findall(r"[A-Za-z]", feedback))
    if hangul < 10:
        return "not Korean"
    if latin > 0.1 * (hangul + latin):
        return "mostly English (leaked reasoning?)"
    for word in MEDICAL_WORDS:
        if word in feedback:
            return f"medical claim ({word})"
    if "지난 세션 바른 자세 비율" not in facts:  # first session: nothing to compare with
        wrong = TREND_WORDS
    elif "(좋아짐)" in facts:
        wrong = WORSE_WORDS
    elif "(나빠짐)" in facts:
        wrong = BETTER_WORDS
    else:  # unchanged
        wrong = BETTER_WORDS + WORSE_WORDS
    for word in wrong:
        if word in feedback:
            return f"trend not in the measurements ({word})"

    def with_int(values):  # "25.0" may be written as "25"
        return set(values) | {v[:-2] for v in values if v.endswith(".0")}

    measured = with_int(re.findall(r"\d+(?:\.\d+)?", facts))
    for n in re.findall(r"\d+(?:\.\d+)?", feedback):
        if n not in measured | GENERIC_NUMBERS:
            return f"number {n} is not in the measurements"
    # A number must also keep its unit: "4회" in the data must not become "50회".
    pairs = {(n, u) for n, u in NUM_UNIT.findall(facts)}
    pairs |= {(n[:-2], u) for n, u in pairs if n.endswith(".0")}
    for n, u in NUM_UNIT.findall(feedback):
        if (n, u) not in pairs and not (n in GENERIC_NUMBERS and u in ("분", "초")):
            return f"'{n}{u}' does not match the measurements"
    return None


@dataclass
class CoachReply:
    feedback: str
    goal: str
    source: str  # model name or "rule"
    seconds: float = 0.0
    tokens_per_sec: Optional[float] = None
    load_sec: Optional[float] = None
    raw: str = ""
    attempts: int = 0
    rejected: List[str] = None  # reasons for rejected replies


class OllamaCoach:
    def __init__(self, model: str, host: str = "http://127.0.0.1:11434", timeout: float = 300,
                 max_tokens: int = 220):
        self.model, self.host, self.timeout, self.max_tokens = model, host.rstrip("/"), timeout, max_tokens
        self._caps: Optional[List[str]] = None

    def _post(self, path: str, payload: dict) -> dict:
        req = urllib.request.Request(self.host + path, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read().decode())

    def available(self) -> bool:
        try:
            with urllib.request.urlopen(self.host + "/api/version", timeout=3):
                return True
        except OSError:
            return False

    def capabilities(self) -> List[str]:
        if self._caps is None:
            try:
                self._caps = self._post("/api/show", {"model": self.model}).get("capabilities") or []
            except OSError:
                self._caps = []
        return self._caps

    def chat(self, messages: List[dict], temperature: float = 0.3, keep_loaded: bool = False) -> Tuple[str, dict]:
        """One non-streaming chat turn. Unless keep_loaded, the model is
        unloaded right after (keep_alive 0) so it never holds memory while the
        camera app runs."""
        messages = [dict(m) for m in messages]
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "keep_alive": "2m" if keep_loaded else 0,
            "options": {"temperature": temperature, "num_predict": self.max_tokens, "num_ctx": 1024},
        }
        if "thinking" in self.capabilities():
            # Qwen3: answer directly. The API flag alone is not honoured by every
            # GGUF chat template, so also use Qwen3's own "/no_think" switch.
            payload["think"] = False
            messages[-1]["content"] += " /no_think"
        data = self._post("/api/chat", payload)
        text = data.get("message", {}).get("content", "")
        # Drop any reasoning that still slipped through (sometimes without the opening tag).
        text = text.split("</think>")[-1].replace("<think>", "").strip()
        return text, data

    def session_reply(self, summary: dict, history: List[dict]) -> CoachReply:
        prev = [h for h in history if h.get("date") != summary.get("date")][-1:]
        facts = describe(summary) + compare_previous(summary, prev[0] if prev else None) + advice(summary)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"측정 결과:\n{EXAMPLE_FACTS}\n\n{ASK}"},
            {"role": "assistant", "content": EXAMPLE_ANSWER},
            {"role": "user", "content": f"측정 결과:\n{facts}\n\n{ASK}"},
        ]
        t0 = time.monotonic()
        rejected: List[str] = []
        feedback, text, data = None, "", {}
        for attempt, temperature in enumerate((0.3, 0.0), 1):
            text, data = self.chat(messages, temperature, keep_loaded=attempt == 1)
            candidate = trim_after_tip(clean_feedback(text), tip_for(summary))
            reason = check_feedback(candidate, facts)
            if reason is None:
                feedback = candidate
                break
            rejected.append(reason)
        else:
            self.unload()
        seconds = time.monotonic() - t0
        tps = None
        if data.get("eval_count") and data.get("eval_duration"):
            tps = data["eval_count"] / (data["eval_duration"] / 1e9)
        load = data["load_duration"] / 1e9 if data.get("load_duration") else None
        if feedback is not None and attempt == 1:
            self.unload()  # first answer was fine; free the memory now
        return CoachReply(feedback=feedback or rule_based_feedback(summary), goal=target_goal(summary),
                          source=self.model if feedback else "rule", seconds=seconds,
                          tokens_per_sec=tps, load_sec=load, raw=text, attempts=attempt,
                          rejected=rejected)

    def unload(self) -> None:
        try:
            self._post("/api/generate", {"model": self.model, "keep_alive": 0})
        except OSError:
            pass


def coach_session(summary: dict, history: List[dict], model: Optional[str]) -> CoachReply:
    """LLM feedback when possible, rule-based text otherwise."""
    if model:
        coach = OllamaCoach(model)
        if coach.available():
            try:
                return coach.session_reply(summary, history)
            except (OSError, ValueError) as e:
                print(f"LLM coach failed ({e}); using rule-based feedback")
        else:
            print("Ollama is not running; using rule-based feedback")
    return CoachReply(rule_based_feedback(summary), target_goal(summary), "rule")
