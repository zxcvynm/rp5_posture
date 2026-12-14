"""Session log and statistics for the posture app.

While the app runs, every change of state (no person / good / which issues are
active) is appended to sessions/<start time>.jsonl. When it stops, a summary
is computed in code (so the numbers are exact) and appended to
sessions/history.jsonl, which the LLM coach reads.
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence


class SessionRecorder:
    def __init__(self, sessions_dir: Optional[Path] = None):
        self.started_wall = datetime.now()
        self.start: Optional[float] = None
        self.last: Optional[float] = None
        self.seconds_present = 0.0
        self.seconds_good = 0.0
        self.issue_seconds: Dict[str, float] = {}
        self.issue_count: Dict[str, int] = {}
        self.issue_longest: Dict[str, float] = {}
        self.view_seconds: Dict[str, float] = {}
        self._running: Dict[str, float] = {}  # issue -> seconds in current episode
        self._state = ""
        self.calibrated = False
        self.dir = sessions_dir
        self.log_path: Optional[Path] = None
        if sessions_dir is not None:
            sessions_dir.mkdir(parents=True, exist_ok=True)
            self.log_path = sessions_dir / f"{self.started_wall:%Y%m%d-%H%M%S}.jsonl"

    def _write(self, record: dict) -> None:
        if self.log_path is not None:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def update(self, now: float, present: bool, active: Sequence[str], view: Optional[str]) -> None:
        """Call once per frame with the stable (monitor) issues, as plain strings."""
        if self.start is None:
            self.start = self.last = now
        dt = now - self.last
        self.last = now
        if present:
            self.seconds_present += dt
            if not active:
                self.seconds_good += dt
            if view:
                self.view_seconds[view] = self.view_seconds.get(view, 0.0) + dt
        for issue in active:
            self.issue_seconds[issue] = self.issue_seconds.get(issue, 0.0) + dt
            if issue not in self._running:
                self._running[issue] = 0.0
                self.issue_count[issue] = self.issue_count.get(issue, 0) + 1
            self._running[issue] += dt
            self.issue_longest[issue] = max(self.issue_longest.get(issue, 0.0), self._running[issue])
        for issue in list(self._running):
            if issue not in active:
                del self._running[issue]

        state = "no_person" if not present else (",".join(active) or "good")
        if state != self._state:
            self._state = state
            self._write({"t": round(now - self.start, 2), "state": state})

    def summary(self) -> dict:
        duration = (self.last - self.start) if self.start is not None else 0.0
        present = self.seconds_present
        issues = {
            name: {"minutes": round(sec / 60, 1), "count": self.issue_count.get(name, 0),
                   "longest_sec": round(self.issue_longest.get(name, 0.0))}
            for name, sec in sorted(self.issue_seconds.items(), key=lambda kv: -kv[1])
        }
        main_view = max(self.view_seconds, key=self.view_seconds.get) if self.view_seconds else None
        return {
            "date": f"{self.started_wall:%Y-%m-%d %H:%M}",
            "duration_min": round(duration / 60, 1),
            "present_min": round(present / 60, 1),
            "good_pct": round(100 * self.seconds_good / present) if present > 0 else None,
            "issues": issues,
            "view": main_view,
            "calibrated": self.calibrated,
            "present_sec": round(present),
        }

    def finish(self, extra: Optional[dict] = None) -> dict:
        """Write the summary to this session's log and to history.jsonl."""
        s = self.summary()
        if extra:
            s.update(extra)
        self._write({"summary": s})
        if self.dir is not None:
            with open(self.dir / "history.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        return s


def load_history(sessions_dir: Path, limit: int = 5) -> List[dict]:
    path = sessions_dir / "history.jsonl"
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows[-limit:]


def load_goal(sessions_dir: Path) -> Optional[str]:
    path = sessions_dir / "next_goal.json"
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("goal") or None
    except (OSError, json.JSONDecodeError):
        return None


def save_goal(sessions_dir: Path, goal: str, source: str) -> None:
    sessions_dir.mkdir(parents=True, exist_ok=True)
    (sessions_dir / "next_goal.json").write_text(
        json.dumps({"goal": goal, "source": source, "created": time.strftime("%Y-%m-%d %H:%M")},
                   ensure_ascii=False, indent=1), encoding="utf-8")
