"""Perception, planning, and control tools with a gate in front of them."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field
import time
from typing import Any, Callable

from .contracts import ExecutionReport, SubtaskCommand


ToolFn = Callable[["ToolCall", "ToolContext"], dict[str, Any]]


@dataclass
class ToolSpec:
    name: str
    component: str
    description: str
    required: tuple[str, ...]
    motion: bool = False
    requires_scene: bool = False
    timeout_s: float = 30.0
    fn: ToolFn | None = None


@dataclass
class ToolCall:
    tool: str
    component: str
    params: dict[str, Any]
    command: SubtaskCommand
    scene_token: str = ""
    timeout_s: float | None = None


@dataclass
class ToolContext:
    station: Any
    world: Any
    vlm: Any
    limits: dict[str, float]


@dataclass
class ToolRegistry:
    tools: dict[str, ToolSpec] = field(default_factory=dict)

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self.tools:
            raise ValueError(f"tool already registered: {spec.name}")
        self.tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self.tools.get(name)

    def for_component(self, component: str) -> list[ToolSpec]:
        return [spec for spec in self.tools.values() if spec.component == component]


class Executor:
    """Validate the tool, parameters, and live scene, then dispatch or refuse."""

    def __init__(
        self,
        registry: ToolRegistry,
        context: ToolContext,
        allow_motion: bool,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.registry = registry
        self.context = context
        self.allow_motion = allow_motion
        self.on_event = on_event

    def dispatch(self, call: ToolCall) -> ExecutionReport:
        started = time.monotonic()
        command = call.command
        spec = self.registry.get(call.tool)
        if self.on_event is not None:
            self.on_event("cerebellum_call", {
                "stage_id": command.subtask_id,
                "component": call.component,
                "tool": call.tool,
                "motion": bool(spec and spec.motion),
                "params": dict(call.params),
            })

        def finish(**kwargs: Any) -> ExecutionReport:
            payload = dict(
                task_id=command.task_id,
                subtask_id=command.subtask_id,
                skill_id=command.skill_id,
                phase="failed",
                success=False,
                status="tool_failed",
                elapsed_s=time.monotonic() - started,
            )
            payload.update(kwargs)
            report = ExecutionReport(**payload)
            report.tool_trace = [
                {
                    "tool": call.tool,
                    "component": call.component,
                    "phase": report.phase,
                    "status": report.status,
                    "params": call.params,
                }
            ]
            if self.on_event is not None:
                self.on_event("cerebellum_result", {
                    "stage_id": command.subtask_id,
                    "component": call.component,
                    "tool": call.tool,
                    "phase": report.phase,
                    "status": report.status,
                    "message": report.message,
                    "elapsed_s": report.elapsed_s,
                    "params": dict(call.params),
                    "observations": {
                        k: v for k, v in (report.observations or {}).items()
                        if k not in {"jpeg_b64", "annotated_jpeg_b64"}
                    },
                })
            return report

        if spec is None or spec.fn is None:
            return finish(phase="blocked", status="unknown_tool", error_code="unknown_tool", message=call.tool)
        if spec.component != call.component:
            return finish(
                phase="blocked",
                status="unknown_tool",
                error_code="unknown_tool",
                message=f"{call.tool} belongs to {spec.component}",
            )
        missing = [name for name in spec.required if name not in call.params]
        if missing:
            return finish(
                phase="blocked",
                status="bad_params",
                error_code="bad_params",
                message="missing " + ",".join(missing),
                errors=missing,
            )
        bounds = check_bounds(call.params, self.context.limits, command.constraints)
        if bounds:
            return finish(phase="blocked", status="out_of_bounds", error_code="out_of_bounds", message=bounds)
        mismatch = end_effector_mismatch(call.params, self.context.station.station)
        if mismatch:
            return finish(phase="blocked", status="ee_mismatch", error_code="ee_mismatch", message=mismatch)
        if spec.requires_scene and (
            not call.scene_token or call.scene_token != self.context.world.scene_token
        ):
            return finish(
                phase="failed",
                status="stale_scene",
                error_code="stale_scene",
                message="perception token does not match the current scene",
            )
        if spec.motion and self.context.world.halted:
            return finish(phase="blocked", status="halted", error_code="halted", message="station is halted")
        if spec.motion and not self.allow_motion:
            return finish(
                phase="planned",
                success=False,
                status="dry_run",
                error_code="",
                message="motion was checked and not sent",
                observations={
                    "planned_effect": True,
                    "command": call.params,
                    "physically_done": False,
                },
            )
        timeout_s = spec.timeout_s
        if call.timeout_s is not None:
            timeout_s = min(timeout_s, call.timeout_s)
        if command.constraints.get("timeout_s") is not None:
            timeout_s = min(timeout_s, float(command.constraints["timeout_s"]))
        try:
            observations = _run_bounded(spec.fn, call, self.context, timeout_s)
        except TimeoutError:
            self.context.world.halted = True
            self.context.station.rollback("timeout")
            return finish(
                phase="rolled_back",
                status="timeout",
                error_code="timeout",
                message=f"tool exceeded {timeout_s:.2f}s and was rolled back",
            )
        except Exception as exc:
            return finish(
                phase="failed",
                status="tool_failed",
                error_code="tool_failed",
                message=str(exc),
                errors=[str(exc)],
            )
        if not isinstance(observations, dict):
            return finish(status="tool_failed", error_code="tool_failed", message="tool returned no object")
        if observations.get("scene_token"):
            self.context.world.scene_token = str(observations["scene_token"])
            self.context.world.perception = observations
        ok = bool(observations.get("ok", False))
        status = str(observations.get("status") or ("ok" if ok else "tool_failed"))
        phase = "success" if ok else "failed"
        if status in {"nudge_primitive_missing", "program_missing"}:
            phase = "blocked"
        return finish(
            phase=phase,
            success=ok,
            status=status,
            error_code="" if ok else status,
            message=str(observations.get("message") or ""),
            observations=observations,
            pose_error=dict(observations.get("pose_error") or {}),
            errors=[] if ok else [status],
        )


class CerebellumAgent:
    def __init__(self, component: str, executor: Executor) -> None:
        self.component = component
        self.executor = executor

    def tools(self) -> list[str]:
        return [spec.name for spec in self.executor.registry.for_component(self.component)]

    def call(
        self,
        tool: str,
        params: dict[str, Any],
        command: SubtaskCommand,
        scene_token: str = "",
    ) -> ExecutionReport:
        return self.executor.dispatch(
            ToolCall(
                tool=tool,
                component=self.component,
                params=params,
                command=command,
                scene_token=scene_token,
                timeout_s=command.constraints.get("timeout_s"),
            )
        )


def check_bounds(
    params: dict[str, Any],
    limits: dict[str, float],
    constraints: dict[str, Any],
) -> str:
    nudge_limit = float(constraints.get("max_nudge_mm", limits["max_nudge_mm"]))
    if "offset_mm" in params:
        offset = params["offset_mm"]
        if not isinstance(offset, dict):
            return "offset_mm must be an object"
        for axis in ("x", "y", "z"):
            if axis not in offset:
                return f"offset_mm missing {axis}"
            try:
                value = float(offset[axis])
            except (TypeError, ValueError):
                return f"offset_mm.{axis} is not a number"
            if abs(value) > nudge_limit + 1e-9:
                return f"nudge {axis}={value} mm exceeds {nudge_limit} mm"
    if "torque_nm" in params:
        torque = float(params["torque_nm"])
        if not 0 < torque <= limits["max_torque_nm"]:
            return f"torque {torque} Nm exceeds {limits['max_torque_nm']} Nm"
    if "gripper_position" in params:
        position = float(params["gripper_position"])
        if not 0 <= position <= 1000:
            return "gripper position must be within 0..1000"
    if "rotate_deg" in params:
        angle = float(params["rotate_deg"])
        if abs(angle) > limits["max_rotate_deg"]:
            return f"rotation {angle} deg exceeds {limits['max_rotate_deg']} deg"
    if "joint_delta_deg" in params:
        for value in params["joint_delta_deg"]:
            if abs(float(value)) > limits["max_joint_delta_deg"]:
                return f"joint delta exceeds {limits['max_joint_delta_deg']} deg"
    if "speed_deg_s" in params:
        speed = float(params["speed_deg_s"])
        if not 0 < speed <= limits["max_speed_deg_s"]:
            return f"joint speed exceeds {limits['max_speed_deg_s']} deg/s"
    return ""


def end_effector_mismatch(params: dict[str, Any], station: dict[str, Any]) -> str:
    arm = params.get("arm")
    effector = params.get("end_effector")
    if arm not in {"left", "right"} or effector in {None, "none"}:
        return ""
    expected = ((station.get("arms") or {}).get(arm) or {}).get("end_effector")
    if expected and effector != expected:
        return f"{arm} arm is fitted with {expected}, not {effector}"
    return ""


def _run_bounded(fn: ToolFn, call: ToolCall, context: ToolContext, timeout_s: float) -> dict[str, Any]:
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(fn, call, context)
    try:
        return future.result(timeout=timeout_s)
    except FutureTimeout as exc:
        raise TimeoutError(str(exc)) from exc
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def trigger_vision(call: ToolCall, context: ToolContext) -> dict[str, Any]:
    return context.station.trigger_vision(call.params["camera"], call.params["mode"])


def vlm_judge(call: ToolCall, context: ToolContext) -> dict[str, Any]:
    prompt_id = str(call.params["prompt_id"])
    images = [str(item) for item in call.params.get("image_paths") or []]
    prompt = str(call.params.get("prompt") or call.command.goal)
    verdict = context.vlm.complete(
        prompt_id,
        prompt,
        images,
        {"seated": False, "offset_mm": {"x": 0, "y": 0, "z": 0}, "confidence": 0, "reason": ""},
    )
    seated = verdict.get("seated")
    return {
        "ok": True,
        "status": "ok",
        "seated": seated,
        "offset_mm": verdict.get("offset_mm") or {"x": 0, "y": 0, "z": 0},
        "confidence": verdict.get("confidence", 0),
        "reason": verdict.get("reason", ""),
        "image_paths": images,
        "prompt_id": prompt_id,
    }


def plan_nudge(call: ToolCall, context: ToolContext) -> dict[str, Any]:
    del context
    return {
        "ok": True,
        "status": "ok",
        "offset_mm": call.params["offset_mm"],
        "frame": "tool",
        "message": "nudge stays inside the configured tool-frame limit",
    }


def apply_nudge(call: ToolCall, context: ToolContext) -> dict[str, Any]:
    return context.station.apply_nudge(call.params["arm"], call.params["offset_mm"])


def gripper_set(call: ToolCall, context: ToolContext) -> dict[str, Any]:
    return context.station.gripper(
        int(call.params["gripper_position"]),
        float(call.params["rotate_deg"]),
    )


def drill_set(call: ToolCall, context: ToolContext) -> dict[str, Any]:
    return context.station.set_drill(
        float(call.params["torque_nm"]),
        str(call.params["direction"]),
        bool(call.params["enable"]),
    )


def home_arms(call: ToolCall, context: ToolContext) -> dict[str, Any]:
    return context.station.home(list(call.params["arms"]))


def read_state(call: ToolCall, context: ToolContext) -> dict[str, Any]:
    del call
    return context.station.read_state()


def run_program(call: ToolCall, context: ToolContext) -> dict[str, Any]:
    return context.station.run_program(str(call.params["program"]), dict(call.params.get("program_args") or {}))


def stop_station(call: ToolCall, context: ToolContext) -> dict[str, Any]:
    del call
    return context.station.stop()


def tile_stage_request(call: ToolCall, context: ToolContext) -> dict[str, Any]:
    from .staged_tile import CORRECTION_MM, INSTALL_RIGHT_PROCESS_ID, VISION_OPERATIONS, correction_offset

    params = call.params
    inspect = call.tool == "inspect_tile_stage"
    op = "inspect" if inspect else params["operation"]
    command = call.command
    kind = command.params.get("stage_kind")
    if kind in VISION_OPERATIONS:
        phase = context.world.perception.get("pose_phase")
        allowed = VISION_OPERATIONS[kind].get(phase, ()) if isinstance(phase, str) else ()
    else:
        allowed = {"correct"} if kind == "align" else {"apply"} if kind not in {"check", "select_tile"} else set()
    if not inspect and (
        op not in allowed or params.get("after") != call.scene_token
        or params["arm"] != command.arm or params["end_effector"] != command.end_effector
    ):
        return {"ok": False, "status": "bad_params"}
    if op == "correct":
        offset = params.get("offset_mm")
        normalized = correction_offset(offset)
        if normalized is None or any(abs(offset[a] - normalized[a]) > 1e-6 for a in normalized):
            return {"ok": False, "status": "out_of_bounds", "message": f"expected one {CORRECTION_MM:g} mm move"}
    request = {
        "operation": op,
        "stage_id": command.subtask_id,
        "tile_index": command.params["tile_index"],
        "arm": command.arm,
        "hole": command.params.get("hole", ""),
        "after": params.get("after", ""),
        "offset_mm": params.get("offset_mm", {}),
    }
    if kind in VISION_OPERATIONS:
        request["screw"] = command.params.get("screw")
    install_right = command.params.get("process_id") == INSTALL_RIGHT_PROCESS_ID
    selected = context.world.selected_tile if install_right else None
    if install_right:
        request["run_id"] = context.world.run_id
    if selected:
        request.update(tile_index=selected["index"], target_id=selected["target_id"],
                       selection_observation_id=selected["observation_id"])
    if gate := command.params.get("guarded_by"):
        authorization = context.world.vision_authorizations.get(gate)
        if not authorization:
            return {"ok": False, "status": "stage_unverified", "message": "no approved insertion image"}
        request["vision_after"] = authorization
    try:
        result = context.station.tile_stage(request)
    except Exception as exc:
        if inspect:
            raise
        result = {"message": str(exc)}
    if not inspect and (not isinstance(result, dict) or result.get("ok") is not True):
        # A dispatched motion with no confirmed outcome is not safe to replay.
        context.world.halted = True
        message = result.get("message", "") if isinstance(result, dict) else "malformed motion reply"
        return {"ok": False, "status": "motion_uncertain", "message": message}
    if inspect and result.get("ok") is True:
        token = result.get("observation_id")
        if not isinstance(token, str) or not token or token == params.get("after"):
            return {"ok": False, "status": "stale_scene", "message": "no new observation for this stage"}
        if selected and (result.get("target_id") != selected["target_id"]
                         or (command.params.get("match_selected_tile") and (
                             result.get("target_matched") is not True or result.get("fresh_frame") is not True
                             or result.get("camera") != command.arm))):
            return {"ok": False, "status": "stage_unverified", "message": "cannot associate the selected tile"}
        result = {**result, "scene_token": token}
    return result


def build_registry() -> ToolRegistry:
    registry = ToolRegistry()
    specs = [
        ToolSpec("trigger_vision", "perception", "触发科学岛相机并读取 result JSON", ("camera", "mode"), fn=trigger_vision),
        ToolSpec("vlm_judge", "perception", "用 Qwen3-VL 看图判断塞入或阶段完成", ("prompt_id",), requires_scene=True, timeout_s=180, fn=vlm_judge),
        ToolSpec("read_state", "perception", "读取双臂反馈，不上使能", (), fn=read_state),
        ToolSpec("plan_nudge", "planning", "用 Qwen3-VL 给出的偏移做工具坐标限位检查", ("offset_mm", "arm", "end_effector"), requires_scene=True, fn=plan_nudge),
        ToolSpec("apply_nudge", "control", "下发不超过限位的微调", ("offset_mm", "arm", "end_effector"), motion=True, requires_scene=True, timeout_s=40, fn=apply_nudge),
        ToolSpec("gripper_set", "control", "左爪开合与旋转", ("gripper_position", "rotate_deg", "arm", "end_effector"), motion=True, requires_scene=True, fn=gripper_set),
        ToolSpec("drill_set", "control", "右电钻力矩与方向", ("torque_nm", "direction", "enable", "arm", "end_effector"), motion=True, requires_scene=True, fn=drill_set),
        ToolSpec("home_arms", "control", "双臂回到配置中的停靠姿态", ("arms",), motion=True, fn=home_arms),
        ToolSpec("run_program", "control", "调用白名单里的官方程序", ("program",), motion=True, fn=run_program),
        ToolSpec("inspect_tile_stage", "perception", "读取当前瓦片工序的现场证据", (), timeout_s=65, fn=tile_stage_request),
        ToolSpec("act_tile_stage", "control", "执行机器人端已绑定的单个示教段", ("operation", "arm", "end_effector"), motion=True, requires_scene=True, timeout_s=200, fn=tile_stage_request),
        ToolSpec("stop", "control", "停止后续运动指令", (), fn=stop_station),
    ]
    for spec in specs:
        registry.register(spec)
    return registry
