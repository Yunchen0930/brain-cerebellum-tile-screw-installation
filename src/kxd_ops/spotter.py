"""Spotter supervision: the executor leads, and the VLM is called only after a confirmed error.

This follows Spotter's screen, judge, repair, verify loop. The screener does not
see a hidden success flag. A terminal safety fault is not sent to the judge.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .brain import LocalRecovery
from .config import load_yaml
from .contracts import ExecutionReport, SubtaskCommand


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LESSONS = ROOT / "configs" / "spotter_lessons.yaml"


@dataclass
class Spotter:
    vlm: Any | None = None
    lessons: list[dict[str, Any]] = field(default_factory=list)
    confirm: int = 2
    max_interventions: int = 4
    screened_windows: int = 0
    flags: int = 0
    judge_calls: int = 0
    interventions: int = 0
    _streak: int = 0

    def consider(self, command: SubtaskCommand, report: ExecutionReport) -> dict[str, Any] | None:
        """Return a repair only after the screener confirms an error."""
        self.screened_windows += 1
        if report.phase in {"success", "planned"}:
            self._streak = 0
            return None
        if report.status in LocalRecovery.terminal:
            self._streak = 0
            return {"action": "block", "judge": False, "lesson": "safety_stop", "reason": report.status}
        self.flags += 1
        self._streak += 1
        if self._streak < self.confirm:
            return None
        if self.interventions >= self.max_interventions:
            self._streak = 0
            return {"action": "block", "judge": False, "lesson": "", "reason": "intervention_cap"}
        action, lesson = self._repair(command, report)
        self.judge_calls += 1
        self.interventions += 1
        self._streak = 0
        return {"action": action, "judge": True, "lesson": lesson, "reason": report.status}

    def summary(self) -> dict[str, int]:
        return {
            "screened_windows": self.screened_windows,
            "flags": self.flags,
            "judge_calls": self.judge_calls,
            "interventions": self.interventions,
        }

    def _repair(self, command: SubtaskCommand, report: ExecutionReport) -> tuple[str, str]:
        lesson = _match_lesson(self.lessons, report.status)
        action = str(lesson.get("repair") or "retry")
        if self.vlm is not None and not getattr(self.vlm, "requires_image", False):
            payload = {
                "subtask_id": command.subtask_id,
                "status": report.status,
                "message": report.message,
                "lesson": lesson.get("text", ""),
            }
            try:
                data = self.vlm.complete("recover", json.dumps(payload, ensure_ascii=False), [], {})
            except Exception:
                data = {}
            proposed = str(data.get("action") or "")
            if proposed in {"retry", "replan_suffix", "block"} and report.status not in LocalRecovery.terminal:
                action = proposed
        if action not in {"retry", "replan_suffix", "block"}:
            action = "retry"
        return action, str(lesson.get("id") or "")


def load_lessons(path: str | Path = DEFAULT_LESSONS) -> list[dict[str, Any]]:
    data = load_yaml(path)
    lessons = data.get("lessons") or []
    if not isinstance(lessons, list):
        raise ValueError("spotter lessons must be a list")
    return lessons


def apply_spotter_decision(
    decision: dict[str, Any] | None,
    report: ExecutionReport,
    scheduler: Any,
) -> None:
    """Let a confirmed repair replace a plain retry. Safety stops stay stopped."""
    if not decision or not report.recovery:
        return
    report.recovery["spotter"] = {
        "action": decision["action"],
        "judge": bool(decision.get("judge")),
        "lesson": decision.get("lesson", ""),
        "reason": decision.get("reason", ""),
    }
    if decision["action"] not in {"replan_suffix", "block"} or report.recovery.get("action") != "retry":
        return
    for subtask_id in report.recovery.get("affected_subtasks") or []:
        if scheduler.phase.get(subtask_id) not in {"success", "planned"}:
            scheduler.mark(subtask_id, "blocked")
    report.recovery["action"] = decision["action"]


def _match_lesson(lessons: list[dict[str, Any]], status: str) -> dict[str, Any]:
    for lesson in lessons:
        if status in {str(item) for item in lesson.get("when") or []}:
            return lesson
    return {"id": "look_again", "repair": "retry", "text": "只重试当前失败段。"}
