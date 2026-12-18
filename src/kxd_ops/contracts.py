"""Unified subtask dispatch and status fields.

Brain modules may be replaced. They still exchange only ``SubtaskCommand`` and
``ExecutionReport``. The report can be viewed as an EmbodiedSkills
``SkillResult`` without changing those fields.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


SUBTASK_FIELDS = (
    "task_id",
    "subtask_id",
    "skill_id",
    "arm",
    "end_effector",
    "goal",
    "preconditions",
    "constraints",
    "completion",
    "params",
    "depends_on",
)

REPORT_FIELDS = (
    "task_id",
    "subtask_id",
    "skill_id",
    "phase",
    "success",
    "status",
    "error_code",
    "message",
    "observations",
    "pose_error",
    "elapsed_s",
    "recovery",
    "tool_trace",
    "errors",
)

PHASES = (
    "pending",
    "preflight",
    "running",
    "verify",
    "planned",
    "success",
    "failed",
    "rolled_back",
    "blocked",
)


@dataclass
class SubtaskCommand:
    task_id: str
    subtask_id: str
    skill_id: str
    arm: str
    end_effector: str
    goal: str
    preconditions: list[str] = field(default_factory=list)
    constraints: dict[str, Any] = field(default_factory=dict)
    completion: dict[str, Any] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    depends_on: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if tuple(data) != SUBTASK_FIELDS:
            raise RuntimeError(f"subtask fields drifted: {tuple(data)}")
        return data


@dataclass
class ExecutionReport:
    task_id: str
    subtask_id: str
    skill_id: str
    phase: str
    success: bool
    status: str
    error_code: str = ""
    message: str = ""
    observations: dict[str, Any] = field(default_factory=dict)
    pose_error: dict[str, Any] = field(default_factory=dict)
    elapsed_s: float = 0.0
    recovery: dict[str, Any] = field(default_factory=dict)
    tool_trace: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if tuple(data) != REPORT_FIELDS:
            raise RuntimeError(f"report fields drifted: {tuple(data)}")
        return data


def blank_report(command: SubtaskCommand, **kwargs: Any) -> ExecutionReport:
    payload = dict(
        task_id=command.task_id,
        subtask_id=command.subtask_id,
        skill_id=command.skill_id,
        phase="pending",
        success=False,
        status="pending",
    )
    payload.update(kwargs)
    return ExecutionReport(**payload)


def to_skill_result(report: ExecutionReport) -> Any:
    """Return an EmbodiedSkills SkillResult for the same execution report."""
    import sys
    from pathlib import Path

    try:
        from clawvla.schema import SkillResult
    except ImportError:
        root = Path(__file__).resolve().parents[3] / "EmbodiedSkills" / "src"
        if not root.exists():
            raise
        sys.path.insert(0, str(root))
        from clawvla.schema import SkillResult

    return SkillResult(
        success=report.success,
        status=report.status,
        output={
            "subtask_id": report.subtask_id,
            "skill_id": report.skill_id,
            "phase": report.phase,
            "observations": report.observations,
            "pose_error": report.pose_error,
            "recovery": report.recovery,
        },
        request_id=report.subtask_id,
        component="cerebellum",
        skill=report.skill_id,
        errors=list(report.errors),
    )
