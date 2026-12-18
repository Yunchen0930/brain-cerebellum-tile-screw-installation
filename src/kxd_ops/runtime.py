"""Closed loop: reuse the process, check each skill, recover only the failed suffix."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Callable

from .adapters import FakeStation, MarvinRemote, WorldState
from .brain import (
    ExecutionChecker,
    LibraryReuse,
    LocalRecovery,
    RuleUnderstander,
    Scheduler,
    YamlDecomposer,
)
from .cerebellum import CerebellumAgent, Executor, ToolContext, build_registry
from .config import station_limits
from .contracts import ExecutionReport, to_skill_result
from .skills import SkillContext, run_skill
from .spotter import Spotter, apply_spotter_decision
from .staged_tile import INSTALL_RIGHT_POINT21_ID, INSTALL_RIGHT_PROCESS_ID, STAGED_PROCESS_IDS, required_operations, unbound_operations


@dataclass
class Runtime:
    station: dict[str, Any]
    process: dict[str, Any]
    mode: str = "plan"
    vlm: Any | None = None
    understander: Any = field(default_factory=RuleUnderstander)
    decomposer: Any = field(default_factory=YamlDecomposer)
    reuse: Any = field(default_factory=LibraryReuse)
    recovery: LocalRecovery | None = None
    station_port: Any | None = None
    spotter: Spotter | None = None
    on_stage: Callable[[str, str, int], None] | None = None
    on_event: Callable[[str, dict[str, Any]], None] | None = None
    image_brain: Any | None = None
    choose_tile: Callable[[list[dict], bytes | None], int | None] | None = None

    def _emit(self, kind: str, payload: dict[str, Any]) -> None:
        if self.on_event is not None:
            self.on_event(kind, payload)

    def run(self, instruction: str) -> dict[str, Any]:
        if self.mode not in {"plan", "simulate", "execute"}:
            raise ValueError(f"unknown mode {self.mode}")
        if self.mode == "execute" and not self.station.get("allow_motion"):
            raise PermissionError("execute mode requires station.allow_motion: true")
        understanding = self.understander.run(instruction, self.process)
        operator_tile = self.process["process_id"] == INSTALL_RIGHT_PROCESS_ID
        if operator_tile:
            understanding.update(tile_index=None, tile_selection="left_camera_operator")
        elif self.process["process_id"] == INSTALL_RIGHT_POINT21_ID:
            understanding["tile_index"] = None
        self._emit("brain_understand", {
            "mode": self.mode,
            "instruction": instruction,
            "process_id": understanding.get("process_id"),
            "tile_index": understanding.get("tile_index"),
            "tile_selection": understanding.get("tile_selection", "fixed"),
            "model": understanding.get("model") or type(self.understander).__name__,
        })
        commands = self.reuse.run(self.decomposer.run(self.process, understanding), understanding)
        self._emit("brain_decompose", {
            "process_id": self.process["process_id"],
            "count": len(commands),
            "first": commands[0].subtask_id if commands else "",
            "last": commands[-1].subtask_id if commands else "",
            "decomposer": type(self.decomposer).__name__,
        })
        scheduler = Scheduler()
        scheduler.load(commands)
        world = WorldState()
        port = self.station_port or _default_port(self.station, self.mode)
        if self.mode == "execute" and self.process["process_id"] in STAGED_PROCESS_IDS:
            if self.station_port is None and self.station.get("adapter") != "marvin_remote":
                raise PermissionError("staged tile execution requires the Marvin robot adapter")
            required = required_operations(self.process)
            if [command.subtask_id for command in commands] != list(required):
                raise PermissionError("staged tile execution must keep the entire reviewed order")
            self._emit("brain_preflight", {"status": "checking", "stage_count": len(required)})
            reply = port.tile_stage({"operation": "describe", "tile_index": understanding["tile_index"]})
            supported = reply.get("stages")
            if reply.get("ok") is not True or not isinstance(supported, dict):
                raise PermissionError(f"stage driver not ready: {reply.get('message', 'no capabilities returned')}")
            missing = unbound_operations(self.process, supported)
            if missing:
                raise PermissionError("unbound stage operations: " + ", ".join(missing))
            if self.process["process_id"] == INSTALL_RIGHT_PROCESS_ID and self.image_brain is None:
                raise PermissionError("install-right requires a brain image judge")
            if operator_tile and self.choose_tile is None:
                raise PermissionError("install-right requires an operator to choose the left-camera target")
            self._emit("brain_preflight", {
                "status": "ok",
                "stage_count": len(supported),
                "brain_model": getattr(self.image_brain, "model", ""),
            })
        limits = station_limits(self.station)
        context = ToolContext(station=port, world=world, vlm=self.vlm, limits=limits)
        executor = Executor(build_registry(), context, allow_motion=self.mode != "plan", on_event=self.on_event)
        skills = SkillContext(
            perception=CerebellumAgent("perception", executor),
            planning=CerebellumAgent("planning", executor),
            control=CerebellumAgent("control", executor),
            station=port,
            world=world,
            mode=self.mode,
            image_brain=self.image_brain,
            choose_tile=self.choose_tile,
            on_event=self.on_event,
        )
        checker = ExecutionChecker(self.vlm, verify_with_vlm=self.spotter is None)
        recovery = self.recovery or LocalRecovery(max_attempts=2)
        reports: list[ExecutionReport] = []
        guard = 0
        limit = max(8, len(commands) * (recovery.max_attempts + 1))
        while guard < limit:
            guard += 1
            command = scheduler.next_ready()
            if command is None:
                break
            world.attempts[command.subtask_id] = world.attempts.get(command.subtask_id, 0) + 1
            attempt = world.attempts[command.subtask_id]
            self._emit("brain_schedule", {
                "stage_id": command.subtask_id,
                "attempt": attempt,
                "goal": command.goal,
                "arm": command.arm,
                "end_effector": command.end_effector,
                "stage_kind": command.params.get("stage_kind", command.skill_id),
                "hole": command.params.get("hole", ""),
            })
            if self.on_stage is not None:
                self.on_stage(command.subtask_id, "start", attempt)
            ready, reason = checker.preconditions(command, world, self.mode)
            if not ready:
                self._emit("brain_precondition", {
                    "stage_id": command.subtask_id, "ok": False, "reason": reason,
                })
                report = ExecutionReport(
                    task_id=command.task_id,
                    subtask_id=command.subtask_id,
                    skill_id=command.skill_id,
                    phase="failed",
                    success=False,
                    status="precondition_failed",
                    error_code="precondition_failed",
                    message=reason,
                    errors=["precondition_failed"],
                )
                report = recovery.handle(command, report, commands, world, scheduler)
                self._emit("brain_recovery", {
                    "stage_id": command.subtask_id, **dict(report.recovery),
                })
                reports.append(report)
                if self.on_stage is not None:
                    self.on_stage(command.subtask_id, report.status, attempt)
                continue
            scheduler.mark(command.subtask_id, "running")
            report = checker.completion(command, run_skill(command, skills), world, self.mode)
            fact = command.completion.get("fact")
            if fact and report.phase == "success":
                world.facts[str(fact)] = "done"
            elif fact and report.phase == "planned":
                world.facts[str(fact)] = "planned"
            elif fact:
                world.facts.pop(str(fact), None)
            self._emit("brain_completion", {
                "stage_id": command.subtask_id,
                "attempt": attempt,
                "phase": report.phase,
                "status": report.status,
                "message": report.message,
            })
            if report.phase in {"success", "planned"}:
                if self.spotter is not None:
                    self.spotter.consider(command, report)
                scheduler.mark(command.subtask_id, report.phase)
                reports.append(report)
            else:
                decision = self.spotter.consider(command, report) if self.spotter is not None else None
                report = recovery.handle(command, report, commands, world, scheduler)
                apply_spotter_decision(decision, report, scheduler)
                self._emit("brain_recovery", {
                    "stage_id": command.subtask_id,
                    **dict(report.recovery),
                    "spotter": decision if isinstance(decision, dict) else None,
                })
                reports.append(report)
            if self.on_stage is not None:
                self.on_stage(command.subtask_id, report.status, attempt)
        phases = set(scheduler.phase.values())
        if phases and phases <= {"success"}:
            outcome = "completed"
        elif phases and phases <= {"success", "planned"}:
            outcome = "planned"
        else:
            outcome = "blocked"
        if operator_tile and world.selected_tile:
            understanding.update(tile_index=world.selected_tile["index"], selected_tile=world.selected_tile)
        return {
            "outcome": outcome,
            "mode": self.mode,
            "understanding": understanding,
            "phases": scheduler.phase,
            "facts": world.facts,
            "attempts": world.attempts,
            "reports": reports,
            "tools": {
                "perception": skills.perception.tools(),
                "planning": skills.planning.tools(),
                "control": skills.control.tools(),
            },
            "skill_result": to_skill_result(reports[-1]).to_dict() if reports else {},
            "spotter": self.spotter.summary() if self.spotter is not None else {},
        }


def write_run(result: dict[str, Any], output_dir: str | Path) -> Path:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "outcome": result["outcome"],
        "mode": result["mode"],
        "understanding": result["understanding"],
        "phases": result["phases"],
        "facts": result["facts"],
        "attempts": result["attempts"],
        "tools": result["tools"],
        "spotter": result.get("spotter") or {},
        "stages": [report.to_dict() for report in result["reports"]],
    }
    (directory / "result.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    skill_report = {
        "process_id": result["understanding"].get("process_id"),
        "skills": [
            {
                "subtask_id": report.subtask_id,
                "skill_id": report.skill_id,
                "status": report.status,
                "failure_mode": report.error_code,
                "promoted": report.phase == "success",
            }
            for report in result["reports"]
        ],
    }
    (directory / "skill_report.json").write_text(
        json.dumps(skill_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return directory


def _default_port(station: dict[str, Any], mode: str) -> Any:
    if mode == "execute" and station.get("adapter") == "marvin_remote":
        return MarvinRemote(station)
    return FakeStation(station)
