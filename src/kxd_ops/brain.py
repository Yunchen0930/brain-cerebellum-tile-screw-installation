"""Replaceable brain modules: understand, decompose, reuse, schedule, recover."""

from __future__ import annotations

import json
import re
from typing import Any, Protocol

from .contracts import ExecutionReport, SubtaskCommand


class TaskUnderstander(Protocol):
    def run(self, instruction: str, process: dict[str, Any]) -> dict[str, Any]:
        ...


class TaskDecomposer(Protocol):
    def run(self, process: dict[str, Any], understanding: dict[str, Any]) -> list[SubtaskCommand]:
        ...


class ProcessReuse(Protocol):
    def run(
        self, commands: list[SubtaskCommand], understanding: dict[str, Any]
    ) -> list[SubtaskCommand]:
        ...


class RuleUnderstander:
    """Keyword understanding. A VLM understander can replace this object."""

    def run(self, instruction: str, process: dict[str, Any]) -> dict[str, Any]:
        keywords = [str(item) for item in process.get("keywords") or []]
        matched = [item for item in keywords if item in instruction] or keywords
        tile_index = 1
        found = re.search(r"第\s*(\d+)\s*块", instruction)
        if found:
            tile_index = int(found.group(1))
        return {
            "process_id": process["process_id"],
            "instruction": instruction,
            "matched_keywords": matched,
            "tile_index": tile_index,
            "reuse": True,
        }


class VlmUnderstander:
    """Task understanding through the brain text model. Invalid answers fall back to the rules."""

    def __init__(self, vlm: Any) -> None:
        self.vlm = vlm

    def run(self, instruction: str, process: dict[str, Any]) -> dict[str, Any]:
        fallback = RuleUnderstander().run(instruction, process)
        catalog = {
            "process_id": process["process_id"],
            "keywords": process.get("keywords") or [],
            "instruction": instruction,
        }
        try:
            data = self.vlm.complete("understand", json.dumps(catalog, ensure_ascii=False), [], {})
        except Exception:
            return fallback
        process_id = str(data.get("process_id") or "")
        if process_id != process["process_id"]:
            process_id = fallback["process_id"]
        try:
            tile_index = int(data.get("tile_index"))
        except (TypeError, ValueError):
            tile_index = int(fallback["tile_index"])
        if tile_index < 1:
            tile_index = int(fallback["tile_index"])
        keywords = data.get("matched_keywords")
        if not isinstance(keywords, list) or not keywords:
            keywords = fallback["matched_keywords"]
        return {
            "process_id": process_id,
            "instruction": instruction,
            "matched_keywords": [str(item) for item in keywords],
            "tile_index": tile_index,
            "reuse": bool(data.get("reuse", True)),
            "model": getattr(self.vlm, "model", ""),
        }


class YamlDecomposer:
    def run(self, process: dict[str, Any], understanding: dict[str, Any]) -> list[SubtaskCommand]:
        task_id = str(understanding.get("process_id") or process["process_id"])
        commands: list[SubtaskCommand] = []
        for stage in process.get("stages") or []:
            params = dict(stage.get("params") or {})
            params["tile_index"] = understanding.get("tile_index", params.get("tile_index", 1))
            params["process_id"] = process["process_id"]
            commands.append(
                SubtaskCommand(
                    task_id=task_id,
                    subtask_id=str(stage["id"]),
                    skill_id=str(stage["skill_id"]),
                    arm=str(stage.get("arm") or "none"),
                    end_effector=str(stage.get("end_effector") or "none"),
                    goal=str(stage.get("goal") or ""),
                    preconditions=[str(item) for item in stage.get("preconditions") or []],
                    constraints=dict(stage.get("constraints") or {}),
                    completion=dict(stage.get("completion") or {}),
                    params=params,
                    depends_on=[str(item) for item in stage.get("depends_on") or []],
                )
            )
        return commands


class VlmDecomposer:
    """Ask the brain model which stored stages to run. Unknown ids keep the full YAML chain."""

    def __init__(self, vlm: Any) -> None:
        self.vlm = vlm
        self.inner = YamlDecomposer()

    def run(self, process: dict[str, Any], understanding: dict[str, Any]) -> list[SubtaskCommand]:
        commands = self.inner.run(process, understanding)
        known = {command.subtask_id: command for command in commands}
        payload = {
            "instruction": understanding.get("instruction", ""),
            "tile_index": understanding.get("tile_index", 1),
            "stages": [
                {
                    "id": command.subtask_id,
                    "skill_id": command.skill_id,
                    "goal": command.goal,
                    "depends_on": command.depends_on,
                }
                for command in commands
            ],
        }
        try:
            data = self.vlm.complete("decompose", json.dumps(payload, ensure_ascii=False), [], {})
        except Exception:
            return commands
        chosen = [str(item) for item in data.get("stage_ids") or []]
        if not chosen or any(item not in known for item in chosen):
            return commands
        selected = set(chosen)

        def add_dependencies(subtask_id: str) -> None:
            for dependency in known[subtask_id].depends_on:
                if dependency in known and dependency not in selected:
                    selected.add(dependency)
                    add_dependencies(dependency)

        for subtask_id in list(selected):
            add_dependencies(subtask_id)
        return [command for command in commands if command.subtask_id in selected]


class LibraryReuse:
    """A complete stored process is reused. Only the tile index is rebound."""

    def run(
        self, commands: list[SubtaskCommand], understanding: dict[str, Any]
    ) -> list[SubtaskCommand]:
        if not understanding.get("reuse", True):
            return commands
        tile_index = understanding.get("tile_index", 1)
        for command in commands:
            command.params["tile_index"] = tile_index
            command.params["reused_process"] = understanding.get("process_id")
        return commands


class Scheduler:
    def __init__(self) -> None:
        self.commands: list[SubtaskCommand] = []
        self.phase: dict[str, str] = {}

    def load(self, commands: list[SubtaskCommand]) -> None:
        self.commands = list(commands)
        self.phase = {command.subtask_id: "pending" for command in commands}

    def next_ready(self) -> SubtaskCommand | None:
        for command in self.commands:
            if self.phase.get(command.subtask_id) != "pending":
                continue
            if all(self.phase.get(dep) in {"success", "planned"} for dep in command.depends_on):
                return command
        return None

    def mark(self, subtask_id: str, phase: str) -> None:
        self.phase[subtask_id] = phase


def dependents(commands: list[SubtaskCommand], subtask_id: str) -> list[str]:
    children = [command.subtask_id for command in commands if subtask_id in command.depends_on]
    ordered: list[str] = []
    for child in children:
        ordered.append(child)
        ordered.extend(dependents(commands, child))
    return ordered


class LocalRecovery:
    """Keep finished stages. Retry the failed stage, otherwise block its suffix."""

    retryable = {
        "not_seated",
        "not_done",
        "perception_failed",
        "stale_scene",
        "completion_failed",
        "tool_failed",
        "precondition_failed",
    }
    terminal = {
        "out_of_bounds", "halted", "timeout", "ee_mismatch", "bad_params", "unknown_tool",
        "stage_unverified", "motion_uncertain", "alignment_unresolved",
    }

    def __init__(self, max_attempts: int = 2) -> None:
        self.max_attempts = max_attempts

    def handle(
        self,
        command: SubtaskCommand,
        report: ExecutionReport,
        commands: list[SubtaskCommand],
        world: Any,
        scheduler: Scheduler,
    ) -> ExecutionReport:
        affected = [command.subtask_id, *dependents(commands, command.subtask_id)]
        preserved = [
            subtask_id
            for subtask_id, phase in scheduler.phase.items()
            if phase in {"success", "planned"} and subtask_id not in affected
        ]
        attempt = int(world.attempts.get(command.subtask_id, 1))
        if report.status in self.terminal or attempt >= self.max_attempts:
            action = "block" if report.status in self.terminal else "replan_suffix"
            for subtask_id in affected:
                if scheduler.phase.get(subtask_id) not in {"success", "planned"}:
                    scheduler.mark(subtask_id, "blocked")
        elif report.status in self.retryable:
            action = "retry"
            scheduler.mark(command.subtask_id, "pending")
        else:
            action = "block"
            for subtask_id in affected:
                if scheduler.phase.get(subtask_id) not in {"success", "planned"}:
                    scheduler.mark(subtask_id, "blocked")
        report.recovery = {
            "action": action,
            "reason": report.status,
            "affected_subtasks": affected,
            "preserved_subtasks": preserved,
            "attempt": attempt,
        }
        return report


class VlmRecovery:
    """Ask the brain model how to continue. Bounds, timeout, and halt stay terminal."""

    def __init__(self, vlm: Any, max_attempts: int = 2) -> None:
        self.vlm = vlm
        self.inner = LocalRecovery(max_attempts)
        self.max_attempts = max_attempts

    def handle(
        self,
        command: SubtaskCommand,
        report: ExecutionReport,
        commands: list[SubtaskCommand],
        world: Any,
        scheduler: Scheduler,
    ) -> ExecutionReport:
        report = self.inner.handle(command, report, commands, world, scheduler)
        if report.status in LocalRecovery.terminal or report.status not in LocalRecovery.retryable:
            return report
        if report.recovery.get("action") != "retry":
            return report
        payload = {
            "subtask_id": command.subtask_id,
            "status": report.status,
            "message": report.message,
            "attempt": report.recovery.get("attempt"),
            "max_attempts": self.max_attempts,
        }
        try:
            data = self.vlm.complete("recover", json.dumps(payload, ensure_ascii=False), [], {})
        except Exception:
            return report
        action = str(data.get("action") or "")
        report.recovery["model"] = getattr(self.vlm, "model", "")
        report.recovery["model_action"] = action
        if action not in {"replan_suffix", "block"}:
            return report
        for subtask_id in report.recovery.get("affected_subtasks") or []:
            if scheduler.phase.get(subtask_id) not in {"success", "planned"}:
                scheduler.mark(subtask_id, "blocked")
        report.recovery["action"] = action
        if data.get("reason"):
            report.recovery["reason"] = str(data["reason"])
        return report


class ExecutionChecker:
    """Acceptance gate between the brain and the cerebellum."""

    def __init__(self, vlm: Any | None = None, verify_with_vlm: bool = True) -> None:
        self.vlm = vlm
        self.verify_with_vlm = verify_with_vlm

    def preconditions(self, command: SubtaskCommand, world: Any, mode: str) -> tuple[bool, str]:
        allowed = {"done"} if mode != "plan" else {"done", "planned"}
        for item in command.preconditions:
            if not item.startswith("fact:"):
                return False, f"unknown precondition {item}"
            fact = item.removeprefix("fact:")
            if world.facts.get(fact) not in allowed:
                return False, f"missing {fact}"
        return True, ""

    def completion(
        self,
        command: SubtaskCommand,
        report: ExecutionReport,
        world: Any,
        mode: str,
    ) -> ExecutionReport:
        del world, mode
        if report.phase in {"blocked", "failed", "rolled_back"}:
            return report
        if not _criterion_met(command, report):
            report.phase = "failed"
            report.success = False
            report.status = "completion_failed"
            report.error_code = "completion_failed"
            report.message = f"completion {command.completion.get('type')} was not met"
            report.errors = [*report.errors, report.error_code]
            return report
        if self.verify_with_vlm and command.completion.get("verifier") == "vlm" and self.vlm is not None:
            images = [str(item) for item in report.observations.get("image_paths") or []]
            if getattr(self.vlm, "requires_image", False) and not _images_exist(images):
                report.phase = "failed"
                report.success = False
                report.status = "observation_stale"
                report.error_code = "observation_stale"
                report.message = "stage image is missing, so the VLM cannot accept it"
                report.errors = [*report.errors, report.error_code]
                return report
            verdict = self.vlm.complete(
                "stage_done",
                f"子任务 {command.subtask_id}：{command.goal}。标准：{command.completion}",
                images,
                {"done": False, "confidence": 0, "reason": ""},
            )
            if verdict.get("done") is False and report.phase == "success":
                report.phase = "failed"
                report.success = False
                report.status = "not_done"
                report.error_code = "not_done"
                report.message = str(verdict.get("reason") or "VLM says the stage is not done")
                report.observations["stage_verdict"] = verdict
                report.errors = [*report.errors, report.error_code]
                return report
            report.observations["stage_verdict"] = verdict
        if report.phase == "planned":
            report.success = False
            report.status = "dry_run"
            return report
        report.phase = "success"
        report.success = True
        report.status = "ok"
        report.error_code = ""
        return report


def _criterion_met(command: SubtaskCommand, report: ExecutionReport) -> bool:
    kind = command.completion.get("type")
    obs = report.observations
    if kind == "vision_ok":
        return bool(obs.get("ok")) and obs.get("mode") == command.completion.get("mode")
    if kind == "drill_seated":
        return obs.get("seated") is True and obs.get("hole") == command.completion.get("hole")
    if kind == "drill_turned":
        return obs.get("turned") is True and obs.get("direction") == command.completion.get("direction")
    if kind == "caught":
        return obs.get("caught") is True
    if kind == "manipulated":
        return obs.get("action") == command.completion.get("action")
    if kind == "prethreaded":
        return obs.get("turns") == command.completion.get("turns") and obs.get("hole") == command.completion.get("hole")
    if kind == "homed":
        return obs.get("homed") is True
    if kind == "tile_stage_verified":
        return obs.get("stage_verified") is True or (report.phase == "planned" and obs.get("stage_planned") is True)
    return False


def _images_exist(paths: list[str]) -> bool:
    from pathlib import Path

    return bool(paths) and all(Path(path).is_file() for path in paths)
