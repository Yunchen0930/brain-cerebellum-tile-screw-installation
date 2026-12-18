"""Run the brain and cerebellum against scene definitions from the three projects.

The physics simulators themselves are not installed here. The task names,
instructions, and success predicates are loaded from their source files, then
executed on a tabletop state. A run counts only when that predicate becomes true.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Callable

from .runtime import Runtime
from .vlm import ScriptedVlm


ROOT = Path(__file__).resolve().parents[3]
ASPIRE_REGISTRY = ROOT / "ASPIRE" / "src" / "cap_harness" / "robosuite" / "registry.py"
RPENT_SUITES = ROOT / "RPent" / "robots" / "libero" / "suites.py"
RPENT_RELATIONS = ROOT / "RPent" / "robots" / "libero" / "flash" / "relations.py"
EMBODIED_SCENE = (
    ROOT
    / "EmbodiedSkills"
    / "artifacts"
    / "libero_long_pro"
    / "videos"
    / "libero_long_pro_task0_ep0_metadata.json"
)


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class SceneStation:
    """Mutable scene. Tools change state; the project's predicate decides success."""

    def __init__(
        self,
        state: dict[str, Any],
        handlers: dict[str, Callable[[dict[str, Any]], None]],
        predicate: Callable[[dict[str, Any]], bool],
        fail_once: dict[str, int] | None = None,
    ) -> None:
        self.state = state
        self.handlers = handlers
        self.predicate = predicate
        self.fail_once = dict(fail_once or {})
        self.calls: list[str] = []
        self._scene = 0
        self.station = {"arms": {}}

    def satisfied(self) -> bool:
        return bool(self.predicate(self.state))

    def trigger_vision(self, camera: str, mode: str) -> dict[str, Any]:
        self._scene += 1
        self.calls.append(f"see:{camera}:{mode}")
        return {
            "ok": True,
            "status": "ok",
            "mode": mode,
            "camera": camera,
            "scene_token": f"scene-{self._scene}",
            "items": [dict(self.state)],
            "state": dict(self.state),
            "predicate": self.satisfied(),
            "message": json.dumps(self.state, ensure_ascii=False),
        }

    def run_program(self, program: str, args: dict[str, Any]) -> dict[str, Any]:
        del args
        self.calls.append(program)
        if self.fail_once.get(program, 0) > 0:
            self.fail_once[program] -= 1
            return {
                "ok": False,
                "status": "perception_failed",
                "message": f"{program} missed the object",
                "state": dict(self.state),
                "predicate": self.satisfied(),
            }
        handler = self.handlers.get(program)
        if handler is None:
            return {"ok": False, "status": "program_missing", "message": program}
        handler(self.state)
        return {
            "ok": True,
            "status": "ok",
            "action": program,
            "state": dict(self.state),
            "predicate": self.satisfied(),
            "message": json.dumps(self.state, ensure_ascii=False),
        }

    def read_state(self) -> dict[str, Any]:
        return {"ok": True, "status": "ok", "state": dict(self.state), "predicate": self.satisfied()}

    def apply_nudge(self, arm: str, offset_mm: dict[str, Any]) -> dict[str, Any]:
        del arm, offset_mm
        return {"ok": False, "status": "program_missing", "message": "scene has no nudge"}

    def gripper(self, position: int, rotate_deg: float) -> dict[str, Any]:
        del position, rotate_deg
        return {"ok": True, "status": "ok"}

    def set_drill(self, torque_nm: float, direction: str, enable: bool) -> dict[str, Any]:
        del torque_nm, direction, enable
        return {"ok": True, "status": "ok"}

    def home(self, arms: list[str]) -> dict[str, Any]:
        return {"ok": True, "status": "ok", "arms": list(arms)}

    def rollback(self, reason: str) -> None:
        self.calls.append(f"rollback:{reason}")

    def stop(self) -> dict[str, Any]:
        return {"ok": True, "status": "ok"}

    def seat_image(self, hole: str) -> str:
        del hole
        return ""


def _stage(stage_id: str, goal: str, depends_on: list[str], fact: str, action: str | None) -> dict[str, Any]:
    completion: dict[str, Any]
    if action is None:
        completion = {"type": "vision_ok", "mode": "scene", "fact": fact}
    else:
        completion = {"type": "manipulated", "action": action, "fact": fact}
    params: dict[str, Any] = {"camera": "head", "mode": "scene"}
    if action is not None:
        params["action"] = action
    return {
        "id": stage_id,
        "skill_id": "scene_act",
        "arm": "right",
        "end_effector": "none",
        "goal": goal,
        "depends_on": depends_on,
        "preconditions": [f"fact:{depends_on[-1]}"] if depends_on else [],
        "constraints": {},
        "completion": completion,
        "params": params,
    }


def _fix_preconditions(stages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    facts = []
    for stage in stages:
        if stage["depends_on"]:
            stage["preconditions"] = [f"fact:{facts[-1]}"]
        facts.append(str(stage["completion"]["fact"]))
    return stages


def aspire_scenes() -> list[dict[str, Any]]:
    registry = _load_module("aspire_robosuite_registry", ASPIRE_REGISTRY)
    by_name = {task.task_name: task for task in registry.ROBOSUITE_TASKS}
    lifting = by_name["cube_lifting"]
    handover = by_name["two_arm_handover"]

    def lift(state: dict[str, Any]) -> None:
        state["cube_z"] = 0.08

    def grasp(state: dict[str, Any]) -> None:
        state["holder"] = "primary"

    def hand(state: dict[str, Any]) -> None:
        state["holder"] = "secondary"

    return [
        {
            "source": "ASPIRE",
            "scene": lifting.task_ref,
            "environment": lifting.environment,
            "language": lifting.language,
            "suite": lifting.suite_name,
            "state": {"cube_z": 0.0},
            "handlers": {"lift": lift},
            "predicate": lambda state: float(state["cube_z"]) > 0.04,
            "fail_once": {},
            "stages": _fix_preconditions(
                [
                    _stage("see_cube", lifting.language, [], "seen", None),
                    _stage("lift_cube", "lift the cube clear of the table", ["see_cube"], "lifted", "lift"),
                ]
            ),
        },
        {
            "source": "ASPIRE",
            "scene": handover.task_ref,
            "environment": handover.environment,
            "language": handover.language,
            "suite": handover.suite_name,
            "state": {"holder": "table"},
            "handlers": {"grasp": grasp, "hand": hand},
            "predicate": lambda state: state["holder"] == "secondary",
            "fail_once": {},
            "stages": _fix_preconditions(
                [
                    _stage("see_hammer", handover.language, [], "seen", None),
                    _stage("grasp_hammer", "primary lifts the hammer", ["see_hammer"], "grasped", "grasp"),
                    _stage("hand_over", "hand the handle to secondary", ["grasp_hammer"], "handed", "hand"),
                ]
            ),
        },
    ]


def embodied_scene() -> dict[str, Any]:
    recorded = json.loads(EMBODIED_SCENE.read_text(encoding="utf-8"))
    language = str(recorded["task_language"])

    def place(name: str) -> Callable[[dict[str, Any]], None]:
        def handler(state: dict[str, Any]) -> None:
            state["basket"].append(name)

        return handler

    return {
        "source": "EmbodiedSkills",
        "scene": recorded["task_name"],
        "environment": recorded["suite"],
        "language": language,
        "suite": f"{recorded['suite']}:{recorded['task_id']}",
        "state": {"basket": []},
        "handlers": {"place_soup": place("alphabet soup"), "place_sauce": place("tomato sauce")},
        "predicate": lambda state: "alphabet soup" in state["basket"] and "tomato sauce" in state["basket"],
        "fail_once": {"place_soup": 1},
        "stages": _fix_preconditions(
            [
                _stage("see_table", language, [], "seen", None),
                _stage("place_soup", "put the alphabet soup in the basket", ["see_table"], "soup", "place_soup"),
                _stage("place_sauce", "put the tomato sauce in the basket", ["place_soup"], "sauce", "place_sauce"),
            ]
        ),
    }


def rpent_scene() -> dict[str, Any]:
    suites = _load_module("rpent_libero_suites", RPENT_SUITES)
    relations = _load_module("rpent_libero_relations", RPENT_RELATIONS)
    suite = "libero_goal_lan"
    language = "lift the bowl and set it onto the plate"
    graph = relations.extract_goal_relations(language)
    goals = [(item.predicate, item.subject, item.object) for item in graph.goals]

    def place(state: dict[str, Any]) -> None:
        state["relations"].append(["on", "bowl", "plate"])

    return {
        "source": "RPent",
        "scene": suite,
        "environment": suites.suite_variant(suite),
        "language": language,
        "suite": suite,
        "state": {"relations": []},
        "handlers": {"place_bowl": place},
        "predicate": lambda state: all(list(goal) in state["relations"] for goal in goals),
        "fail_once": {},
        "stages": _fix_preconditions(
            [
                _stage("see_bowl", language, [], "seen", None),
                _stage("place_bowl", "set the bowl onto the plate", ["see_bowl"], "placed", "place_bowl"),
            ]
        ),
        "goals": goals,
    }


def run_catalog() -> dict[str, Any]:
    cases = [*aspire_scenes(), embodied_scene(), rpent_scene()]
    reports = []
    for case in cases:
        station = SceneStation(case["state"], case["handlers"], case["predicate"], case["fail_once"])
        before = station.satisfied()
        process = {
            "process_id": case["scene"],
            "keywords": [case["language"][:12] or case["scene"]],
            "stages": case["stages"],
        }
        result = Runtime(
            station={"allow_motion": False, "adapter": "scene"},
            process=process,
            mode="simulate",
            vlm=ScriptedVlm(),
            station_port=station,
        ).run(case["language"])
        reports.append(
            {
                "source": case["source"],
                "scene": case["scene"],
                "environment": case["environment"],
                "suite": case["suite"],
                "language": case["language"],
                "predicate_before": before,
                "predicate_after": station.satisfied(),
                "outcome": result["outcome"],
                "attempts": result["attempts"],
                "final_state": station.state,
                "passed": before is False and station.satisfied() and result["outcome"] == "completed",
            }
        )
    return {
        "physics": "not_run",
        "note": "任务名、指令和成功条件来自三个项目的源文件；桌面状态由小脑工具改写。MuJoCo、LIBERO 和 RoboCasa 没有启动。",
        "passed": sum(1 for item in reports if item["passed"]),
        "total": len(reports),
        "scenes": reports,
    }


def main() -> int:
    report = run_catalog()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] == report["total"] else 2
