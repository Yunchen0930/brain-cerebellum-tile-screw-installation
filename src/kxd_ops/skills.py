"""Task skills. Each skill calls perception, planning, and control through the gate."""

from __future__ import annotations

from dataclasses import dataclass
import math
import sys
from typing import Any, Callable

from .cerebellum import CerebellumAgent
from .contracts import ExecutionReport, SubtaskCommand
from . import install_vision
from .staged_tile import VISION_ALIGNMENT_STEPS, VISION_OPERATIONS, VISION_RETRIES


@dataclass
class SkillContext:
    perception: CerebellumAgent
    planning: CerebellumAgent
    control: CerebellumAgent
    station: Any
    world: Any
    mode: str
    image_brain: Any | None = None
    choose_tile: Callable[[list[dict], bytes | None], int | None] | None = None
    on_event: Callable[[str, dict[str, Any]], None] | None = None

    def emit(self, kind: str, payload: dict[str, Any]) -> None:
        if self.on_event is not None:
            self.on_event(kind, payload)


SkillFn = Callable[[SubtaskCommand, SkillContext], ExecutionReport]


def run_skill(command: SubtaskCommand, context: SkillContext) -> ExecutionReport:
    handler = SKILLS.get(command.skill_id)
    if handler is None:
        report = _base(command, phase="blocked", status="unknown_tool", message=command.skill_id)
        report.error_code = "unknown_tool"
        report.errors = ["unknown_tool"]
        return report
    return handler(command, context)


def perceive_holes(command: SubtaskCommand, context: SkillContext) -> ExecutionReport:
    report = context.perception.call(
        "trigger_vision",
        {"camera": command.params["camera"], "mode": command.params["mode"]},
        command,
    )
    _attach_images(report)
    return _finish(command, [report], report.observations, force_phase=report.phase)


def drill_seat(command: SubtaskCommand, context: SkillContext) -> ExecutionReport:
    hole = str(command.params["hole"])
    camera = str(command.params.get("camera") or "right")
    max_nudges = int(command.params.get("max_nudges", 2))
    trace: list[ExecutionReport] = []
    seated = False
    nudges = 0
    images: list[str] = []
    while True:
        perceived = context.perception.call(
            "trigger_vision",
            {"camera": camera, "mode": command.params.get("mode") or "holes"},
            command,
        )
        trace.append(perceived)
        if perceived.phase not in {"success", "planned"}:
            return _finish(command, trace, perceived.observations, force_phase=perceived.phase, status=perceived.status)
        token = str(perceived.observations.get("scene_token") or "")
        images = _image_list(perceived, context.station.seat_image(hole))
        judged = context.perception.call(
            "vlm_judge",
            {
                "prompt_id": "drill_seated",
                "prompt": f"孔位 {hole}。只判断电钻头是否塞进该螺孔。",
                "image_paths": images,
                "hole": hole,
            },
            command,
            scene_token=token,
        )
        trace.append(judged)
        if judged.phase not in {"success", "planned"}:
            return _finish(command, trace, judged.observations, force_phase=judged.phase, status=judged.status)
        seated = judged.observations.get("seated") is True
        if seated or nudges >= max_nudges:
            break
        step_mm = float(command.params.get("step_mm", 2.0))
        offset = tool_step_mm(judged.observations.get("offset_mm") or {}, step_mm)
        if offset is None:
            return _finish(
                command,
                trace,
                {"seated": False, "hole": hole, "nudges": nudges, "image_paths": images},
                force_phase="failed",
                status="not_seated",
                message="the model reported the drill is out of the hole but gave no direction",
            )
        planned = context.planning.call(
            "plan_nudge",
            {"offset_mm": offset, "arm": command.arm, "end_effector": command.end_effector},
            command,
            scene_token=token,
        )
        trace.append(planned)
        if planned.phase == "blocked":
            return _finish(command, trace, planned.observations, force_phase="blocked", status=planned.status)
        applied = context.control.call(
            "apply_nudge",
            {
                "offset_mm": planned.observations.get("offset_mm") or offset,
                "arm": command.arm,
                "end_effector": command.end_effector,
            },
            command,
            scene_token=token,
        )
        trace.append(applied)
        nudges += 1
        if applied.phase in {"blocked", "failed", "rolled_back"}:
            return _finish(command, trace, applied.observations, force_phase=applied.phase, status=applied.status)
    observations = {"seated": seated, "hole": hole, "nudges": nudges, "image_paths": images}
    if not seated:
        return _finish(
            command,
            trace,
            observations,
            force_phase="failed",
            status="not_seated",
            message="drill bit is not seated in the screw hole",
        )
    return _finish(command, trace, observations)


def drill_turn(command: SubtaskCommand, context: SkillContext) -> ExecutionReport:
    perceived = context.perception.call(
        "trigger_vision",
        {"camera": "right", "mode": "holes"},
        command,
    )
    if perceived.phase not in {"success", "planned"}:
        return _finish(command, [perceived], perceived.observations, force_phase=perceived.phase, status=perceived.status)
    token = str(perceived.observations.get("scene_token") or "")
    turned = context.control.call(
        "drill_set",
        {
            "torque_nm": float(command.params.get("torque_nm", 5)),
            "direction": command.params["direction"],
            "enable": True,
            "arm": command.arm,
            "end_effector": command.end_effector,
        },
        command,
        scene_token=token,
    )
    observations = {
        "turned": turned.phase in {"success", "planned"},
        "direction": command.params["direction"],
        "hole": command.params["hole"],
        "image_paths": _image_list(perceived, ""),
    }
    return _finish(
        command,
        [perceived, turned],
        observations,
        force_phase=turned.phase,
        status=turned.status,
        message=turned.message,
    )


def catch_with_tray(command: SubtaskCommand, context: SkillContext) -> ExecutionReport:
    perceived = context.perception.call(
        "trigger_vision",
        {"camera": command.params["camera"], "mode": command.params["mode"]},
        command,
    )
    if perceived.phase not in {"success", "planned"}:
        return _finish(command, [perceived], perceived.observations, force_phase=perceived.phase, status=perceived.status)
    items = perceived.observations.get("items") or []
    if not items:
        return _finish(
            command,
            [perceived],
            {"caught": False, "image_paths": _image_list(perceived, "")},
            force_phase="failed",
            status="perception_failed",
            message="tray target was not seen",
        )
    token = str(perceived.observations.get("scene_token") or "")
    gripped = context.control.call(
        "gripper_set",
        {
            "gripper_position": 400,
            "rotate_deg": 0,
            "arm": command.arm,
            "end_effector": command.end_effector,
        },
        command,
        scene_token=token,
    )
    observations = {"caught": gripped.phase in {"success", "planned"}, "image_paths": _image_list(perceived, "")}
    return _finish(command, [perceived, gripped], observations, force_phase=gripped.phase, status=gripped.status)


def pick_place(command: SubtaskCommand, context: SkillContext) -> ExecutionReport:
    action = str(command.params["action"])
    perceived = context.perception.call(
        "trigger_vision",
        {"camera": command.params["camera"], "mode": command.params["mode"]},
        command,
    )
    if perceived.phase not in {"success", "planned"}:
        return _finish(command, [perceived], perceived.observations, force_phase=perceived.phase, status=perceived.status)
    token = str(perceived.observations.get("scene_token") or "")
    position = 0 if action == "pick" else 1000
    gripped = context.control.call(
        "gripper_set",
        {
            "gripper_position": position,
            "rotate_deg": 0,
            "arm": command.arm,
            "end_effector": command.end_effector,
        },
        command,
        scene_token=token,
    )
    observations = {
        "action": action,
        "object": command.params.get("object"),
        "image_paths": _image_list(perceived, ""),
    }
    return _finish(command, [perceived, gripped], observations, force_phase=gripped.phase, status=gripped.status)


def prethread(command: SubtaskCommand, context: SkillContext) -> ExecutionReport:
    perceived = context.perception.call(
        "trigger_vision",
        {"camera": command.params["camera"], "mode": command.params["mode"]},
        command,
    )
    if perceived.phase not in {"success", "planned"}:
        return _finish(command, [perceived], perceived.observations, force_phase=perceived.phase, status=perceived.status)
    token = str(perceived.observations.get("scene_token") or "")
    closed = context.control.call(
        "gripper_set",
        {
            "gripper_position": 0,
            "rotate_deg": 0,
            "arm": command.arm,
            "end_effector": command.end_effector,
        },
        command,
        scene_token=token,
    )
    if closed.phase in {"blocked", "failed", "rolled_back"}:
        return _finish(command, [perceived, closed], closed.observations, force_phase=closed.phase, status=closed.status)
    turns = int(command.params.get("turns", 2))
    rotated = context.control.call(
        "gripper_set",
        {
            "gripper_position": 0,
            "rotate_deg": turns * 360,
            "arm": command.arm,
            "end_effector": command.end_effector,
        },
        command,
        scene_token=token,
    )
    observations = {
        "turns": turns if rotated.phase in {"success", "planned"} else 0,
        "hole": command.params["hole"],
        "image_paths": _image_list(perceived, ""),
    }
    return _finish(command, [perceived, closed, rotated], observations, force_phase=rotated.phase, status=rotated.status)


def scene_act(command: SubtaskCommand, context: SkillContext) -> ExecutionReport:
    """One scene step: look, then apply the named action to the scene state."""
    perceived = context.perception.call(
        "trigger_vision",
        {"camera": command.params.get("camera") or "head", "mode": command.params.get("mode") or "scene"},
        command,
    )
    if perceived.phase not in {"success", "planned"}:
        return _finish(command, [perceived], perceived.observations, force_phase=perceived.phase, status=perceived.status)
    action = command.params.get("action")
    if not action:
        observations = dict(perceived.observations)
        observations["ok"] = True
        observations["mode"] = command.params.get("mode") or "scene"
        return _finish(command, [perceived], observations, force_phase=perceived.phase)
    acted = context.control.call(
        "run_program",
        {"program": action, "program_args": dict(command.params.get("args") or {})},
        command,
        scene_token=str(perceived.observations.get("scene_token") or ""),
    )
    observations = dict(acted.observations)
    observations["action"] = action if acted.phase in {"success", "planned"} else ""
    return _finish(
        command,
        [perceived, acted],
        observations,
        force_phase=acted.phase,
        status=acted.status,
        message=acted.message,
    )


def tile_stage(command: SubtaskCommand, context: SkillContext) -> ExecutionReport:
    from .staged_tile import MAX_CORRECTIONS, correction_offset

    if context.mode == "plan":
        return _finish(command, [], {"stage_planned": True}, force_phase="planned")

    kind = command.params["stage_kind"]
    if kind == "select_tile":
        return select_install_tile(command, context)
    if kind == "vision_left_seat":
        return left_outside_align(command, context)
    if kind in VISION_OPERATIONS:
        return visual_install_stage(command, context, kind)
    trace: list[ExecutionReport] = []
    after = ""
    seen: set[str] = set()
    corrections = 0
    dispatched = False

    def finish(report: ExecutionReport, status: str | None = None, **extra: Any) -> ExecutionReport:
        return _finish(
            command, trace, {**report.observations, **extra, "corrections": corrections},
            force_phase="failed" if status else report.phase,
            status=status or report.status, message=report.message,
        )

    interactive_rescan = (
        kind == "check"
        and command.params.get("match_selected_tile") is True
        and context.mode == "execute"
        and context.choose_tile is not None
    )

    def ask_rescan(reason: str) -> bool:
        if not interactive_rescan:
            return False
        print(f"{command.subtask_id} 识别/匹配失败：{reason}", file=sys.stderr, flush=True)
        choice = context.choose_tile([], None)
        return type(choice) is int and choice == 0

    while True:
        observed = context.perception.call("inspect_tile_stage", {"after": after}, command)
        trace.append(observed)
        if observed.phase not in {"success", "planned"}:
            if ask_rescan(observed.message or observed.status or "识别失败"):
                continue
            return finish(observed, "stage_unverified" if dispatched else None)
        evidence = observed.observations
        token = evidence["scene_token"]
        if token in seen:
            return finish(observed, "stage_unverified" if dispatched else "stale_scene")
        seen.add(token)
        if evidence.get("done") is True:
            if kind == "align" and (evidence.get("seated") is not True
                                    or evidence.get("hole") != command.params["hole"]):
                return finish(observed, "stage_unverified")
            if kind == "prethread" and (evidence.get("hole") != command.params["hole"]
                                        or evidence.get("verified_turns") != 2):
                return finish(observed, "stage_unverified")
            return finish(observed, stage_verified=True)
        if dispatched and kind != "align":
            # Do not repeat a release, approach, or rotation based only on a
            # failed check. The arm or fixture could already have moved.
            return finish(observed, "stage_unverified")
        if kind == "check":
            if ask_rescan(observed.message or "未匹配到目标瓦片"):
                continue
            return finish(observed, "not_done")
        offset: dict[str, float] = {}
        if kind == "align":
            proposed = correction_offset(evidence.get("offset_tool_mm"))
            if corrections >= MAX_CORRECTIONS or evidence.get("safe_to_correct") is not True or proposed is None:
                # This is deliberately not retryable: a new stage attempt
                # must not silently reset the total travel budget.
                return finish(observed, "alignment_unresolved")
            offset = proposed
        elif evidence.get("ready") is not True or (kind == "prethread" and (
            evidence.get("seated") is not True or evidence.get("hole") != command.params["hole"]
        )):
            return finish(observed, "precondition_failed")
        params = {
            "operation": "correct" if kind == "align" else "apply",
            "arm": command.arm, "end_effector": command.end_effector, "after": token,
        }
        if offset:
            params["offset_mm"] = offset
        moved = context.control.call("act_tile_stage", params, command, scene_token=token)
        trace.append(moved)
        if moved.phase == "planned":
            return finish(moved, stage_planned=True)
        if moved.phase != "success":
            return finish(moved)
        dispatched = True
        corrections += kind == "align"
        after = token


def select_install_tile(command: SubtaskCommand, context: SkillContext) -> ExecutionReport:
    trace: list[ExecutionReport] = []
    seen: set[str] = set()
    after = ""
    interactive = context.mode == "execute" and context.choose_tile is not None

    def finish(status: str, message: str, **observations: Any) -> ExecutionReport:
        return _finish(command, trace, {"stage_verified": status == "ok", **observations},
                       force_phase="success" if status == "ok" else "failed",
                       status=status, message=message)

    def ask_retry(reason: str) -> bool:
        if not interactive:
            return False
        print(f"左腕选砖识别失败：{reason}", file=sys.stderr, flush=True)
        choice = context.choose_tile([], None)
        return type(choice) is int and choice == 0

    scans = 0
    while interactive or scans < 3:
        scans += 1
        observed = context.perception.call("inspect_tile_stage", {"after": after}, command)
        evidence = observed.observations
        image = install_vision.decode_jpeg(evidence.pop("annotated_jpeg_b64", None))
        trace.append(observed)
        token = evidence.get("scene_token")
        if (observed.phase != "success" or not token or token in seen or evidence.get("camera") != "left"
                or evidence.get("fresh_frame") is not True or evidence.get("at_rest") is not True):
            reason = observed.message or "没有收到观察位的左腕新感知结果"
            if ask_retry(reason):
                continue
            return finish("stage_unverified", "没有收到观察位的左腕新感知结果")
        after = token
        seen.add(token)
        raw = evidence.get("candidates")
        if not isinstance(raw, list) or not raw or len(raw) > 50:
            if ask_retry("左腕未识别出可供选择的瓦片"):
                continue
            return finish("stage_unverified", "左腕未识别出可供选择的瓦片")
        candidates: dict[int, dict] = {}
        target_ids: set[str] = set()
        invalid = False
        for item in raw:
            index = item.get("index") if isinstance(item, dict) else None
            target_id = item.get("target_id") if isinstance(item, dict) else None
            if (type(index) is not int or index <= 0 or index in candidates or not isinstance(target_id, str)
                    or not target_id.strip() or len(target_id) > 128 or target_id in target_ids):
                invalid = True
                break
            candidates[index] = item
            target_ids.add(target_id)
        if invalid:
            if ask_retry("瓦片编号或实体标识无效/重复"):
                continue
            return finish("stage_unverified", "瓦片编号或实体标识无效/重复")
        if context.mode == "execute" and (context.choose_tile is None or image is None):
            if ask_retry("真机选择需要操作员和左腕编号结果图"):
                continue
            return finish("stage_unverified", "真机选择需要操作员和左腕编号结果图")
        choice = (context.choose_tile(list(candidates.values()), image)
                  if context.choose_tile is not None else min(candidates))
        if type(choice) is int and choice == 0:
            context.emit("skill_decision", {
                "stage_id": command.subtask_id, "decision": "rescan",
                "reason": "操作员选择 0，重新触发左腕识别",
            })
            continue
        if type(choice) is not int or choice not in candidates:
            return finish("stage_unverified", "操作员取消，或没有选择本次识别的编号")
        selection = {"index": choice, "target_id": candidates[choice]["target_id"], "observation_id": token}
        context.world.selected_tile = selection
        context.emit("skill_decision", {
            "stage_id": command.subtask_id, "decision": "lock_tile",
            "reason": f"锁定瓦片 #{choice} (target_id={selection['target_id'][:8]})",
        })
        return finish("ok", "已锁定操作员选择的瓦片", selected_tile=selection)
    return finish("stage_unverified", "重新识别达到上限，未选择瓦片")


def left_outside_align(command: SubtaskCommand, context: SkillContext) -> ExecutionReport:
    """Use the selected tile image to reach the hole, then servo on align errors."""
    after = ""
    frame_number = -1
    scene_tokens: set[str] = set()
    attempts = 0
    unstable = 0
    servo_restarts = 0
    seen_phase = ""
    trace: list[ExecutionReport] = []
    decisions: list[dict] = []
    selected = context.world.selected_tile
    target_index = selected["index"] if selected else command.params["tile_index"]

    def finish(status: str, message: str = "") -> ExecutionReport:
        success = status == "ok"
        return _finish(command, trace, {"stage_verified": success, "vision_decisions": decisions,
                                        "pose_adjustments": attempts},
                       force_phase="success" if success else "failed", status=status, message=message)

    while True:
        observed = context.perception.call("inspect_tile_stage", {"after": after}, command)
        evidence = observed.observations
        image = evidence.pop("jpeg_b64", None)
        trace.append(observed)
        if observed.phase != "success":
            return finish("stage_unverified", observed.message)
        frame = evidence.get("frame_number")
        token = evidence.get("scene_token")
        phase = evidence.get("pose_phase")
        if (type(frame) is not int or frame <= frame_number or not token or token in scene_tokens
                or evidence.get("fresh_frame") is not True or evidence.get("at_rest") is not True
                or phase not in {"outside", "at_insert"} or evidence.get("target_locked") is not True
                or evidence.get("camera") != "left" or evidence.get("hole") != command.params["hole"]
                or type(evidence.get("tile_index")) is not type(target_index)
                or evidence.get("tile_index") != target_index
                or evidence.get("screw") != command.params["screw"]):
            return finish("stage_unverified", "图像过期、相机/目标不匹配或未停在孔外")
        frame_number = frame
        scene_tokens.add(token)
        after = token
        if phase == "at_insert":
            if evidence.get("inserted") is not True:
                return finish("stage_unverified", "未确认完成对齐后的推进旋入")
            context.emit("skill_decision", {
                "stage_id": command.subtask_id, "decision": "insert_confirmed",
                "reason": "推进+4800°旋入+松爪已完成，跳过贴孔遮挡视角，进入下一阶段",
            })
            context.world.vision_authorizations[command.subtask_id] = token
            return finish("ok")
        lat = evidence.get("lateral_mm")
        ang = evidence.get("angle_deg")
        gap = evidence.get("gap_mm")
        err_text = f"lateral={lat:.2f}mm, angle={ang:.2f}°, gap={gap:.2f}mm" if all(
            type(v) in (int, float) for v in (lat, ang, gap)
        ) else ""
        if evidence.get("align_retry") is True:
            unstable += 1
            context.emit("skill_decision", {
                "stage_id": command.subtask_id, "decision": "align_retry",
                "reason": f"帧间不稳 ({unstable}/3)：{evidence.get('message') or '重试采样'}",
            })
            if unstable >= 3:
                return finish("alignment_unresolved", "连续 3 次不稳定，停在孔外")
            continue
        unstable = 0
        if evidence.get("align_stop") is True:
            retry = evidence.get("safe_to_restart_servo") is True and servo_restarts < 2
            operation = "restart_servo" if retry else "return_servo" if evidence.get("safe_to_return_servo") is True else ""
            context.emit("skill_decision", {
                "stage_id": command.subtask_id,
                "decision": operation or "align_abort",
                "reason": f"{evidence.get('message') or '视觉伺服中止'}"
                          + (f" ({err_text})" if err_text else "")
                          + (f"，回调用位第 {servo_restarts + 1}/2 次重启" if retry
                             else "，回到调用位停止" if operation == "return_servo" else ""),
            })
            if not operation:
                return finish("alignment_unresolved", str(evidence.get("message") or "停在孔外，不推进"))
            motion = context.control.call(
                "act_tile_stage", {"operation": operation, "arm": command.arm,
                                   "end_effector": command.end_effector, "after": token},
                command, scene_token=token,
            )
            trace.append(motion)
            if motion.phase != "success":
                return finish("motion_uncertain", motion.message)
            if not retry:
                return finish("alignment_unresolved", str(evidence.get("message") or "视觉伺服失败，已回到调用位置"))
            servo_restarts += 1
            attempts = 0
            unstable = 0
            seen_phase = ""
            continue
        if evidence.get("aligned") is True:
            if evidence.get("safe_to_reinsert") is not True:
                return finish("alignment_unresolved", "对齐结果不允许推进")
            context.emit("skill_decision", {
                "stage_id": command.subtask_id, "decision": "reinsert",
                "reason": f"孔外对齐收敛 ({err_text})，执行推进 + 4800° 旋入 + 松爪",
            })
            motion = context.control.call(
                "act_tile_stage", {"operation": "reinsert", "arm": command.arm,
                                   "end_effector": command.end_effector, "after": token},
                command, scene_token=token,
            )
            trace.append(motion)
            if motion.phase != "success":
                return finish("motion_uncertain", motion.message)
            continue
        align_phase = evidence.get("align_phase")
        if align_phase not in {"axis", "depth"}:
            return finish("stage_unverified", "孔外对准阶段缺失")
        if align_phase != seen_phase:
            seen_phase = align_phase
            attempts = 0
        if evidence.get("phase_advanced") is True:
            context.emit("skill_decision", {
                "stage_id": command.subtask_id, "decision": "phase_advanced",
                "reason": f"轴线对准达标 ({err_text})，切换至 depth 深度对准阶段",
            })
            continue
        if attempts >= 12:
            return finish("alignment_unresolved", "12 次仍未对齐，停在孔外不推进")
        step_mm = evidence.get("adjustment_mm")
        step_deg = evidence.get("adjustment_deg")
        limit_deg = 5.0 if command.params.get("hole") == "lower" else 4.0
        if (evidence.get("safe_to_align_pose") is not True or type(step_mm) not in (int, float)
                or type(step_deg) not in (int, float) or step_mm > 5 or step_deg > limit_deg
                or step_mm < 0 or step_deg < 0):
            return finish("alignment_unresolved", "孔外修正量无效或超过单步限制")
        context.emit("skill_decision", {
            "stage_id": command.subtask_id, "decision": "align_pose",
            "reason": f"[{align_phase} 第 {attempts + 1}/12 步] 误差({err_text}) -> 修正 {step_mm:.2f}mm / {step_deg:.2f}°",
        })
        motion = context.control.call(
            "act_tile_stage", {"operation": "align_pose", "arm": command.arm,
                               "end_effector": command.end_effector, "after": token},
            command, scene_token=token,
        )
        trace.append(motion)
        if motion.phase != "success":
            return finish("motion_uncertain", motion.message)
        attempts += 1


def visual_install_stage(command: SubtaskCommand, context: SkillContext, kind: str) -> ExecutionReport:
    grasp = kind == "vision_grasp"
    initial = "lift_40" if grasp else "at_insert"
    phase = initial
    next_phase = {"retract": "withdrawn", "align_pose": "aligned", "reinsert": "at_insert",
                  "retry_grasp": "lift_40"}
    after = ""
    frame_number = -1
    scene_tokens: set[str] = set()
    attempts = 0
    adjustments = 0
    trace: list[ExecutionReport] = []
    decisions: list[dict] = []
    selected = context.world.selected_tile
    target_index = selected["index"] if selected else command.params["tile_index"]

    def finish(status: str, message: str = "") -> ExecutionReport:
        success = status == "ok"
        return _finish(command, trace, {"stage_verified": success, "vision_decisions": decisions,
                                        "local_retries": attempts, "pose_adjustments": adjustments},
                       force_phase="success" if success else "failed", status=status, message=message)

    while True:
        observed = context.perception.call("inspect_tile_stage", {"after": after}, command)
        evidence = observed.observations
        image = evidence.pop("jpeg_b64", None)  # Keep images out of run/trace JSON.
        trace.append(observed)
        if observed.phase != "success":
            return finish("stage_unverified", observed.message)
        frame = evidence.get("frame_number")
        token = evidence.get("scene_token")
        if (type(frame) is not int or frame <= frame_number or not token or token in scene_tokens
                or evidence.get("fresh_frame") is not True or evidence.get("at_rest") is not True
                or evidence.get("pose_phase") != phase or evidence.get("target_locked") is not True
                or evidence.get("camera") != command.arm or evidence.get("hole") != command.params["hole"]
                or "tile_index" not in evidence
                or type(evidence["tile_index"]) is not type(target_index)
                or evidence["tile_index"] != target_index
                or (grasp and (type(evidence.get("screw")) is not int or evidence["screw"] != command.params["screw"]
                               or evidence.get("at_lift_40") is not True))):
            return finish("stage_unverified", "图像过期、相机/目标不匹配或未到预期检查位")
        frame_number = frame
        scene_tokens.add(token)
        if grasp:
            # Match play_left_arm_right.screw_is_held: left-camera grasp.held.
            held = evidence.get("screw_held")
            if type(held) is not bool:
                context.emit("skill_decision", {
                    "stage_id": command.subtask_id, "decision": "stop_unknown",
                    "reason": "左腕 grasp 感知未返回 held，停止并阻断下游",
                })
                return finish("stage_unverified", "左腕 grasp 感知结果无效")
            score = evidence.get("grasp_score")
            score_text = f"{float(score):.2f}" if type(score) in (int, float) else "无"
            verdict = "confirmed" if held else "rejected"
            decisions.append({"frame_number": frame, "phase": phase, "verdict": verdict,
                              "source": "left_grasp", "grasp_score": score})
            context.emit("skill_decision", {
                "stage_id": command.subtask_id,
                "decision": "grasp_held" if held else "grasp_miss",
                "reason": f"左腕 grasp 感知：{'已抓住' if held else '没抓住'}，置信度 {score_text}"
                          + (f"（{evidence.get('grasp_error')}）" if evidence.get("grasp_error") else ""),
            })
        else:
            prompt = (
                "alignment_view" if phase != initial else
                {"vision_left_seat": "left_seat", "vision_right_seat": "right_seat"}[kind]
            )
            verdict = install_vision.judge(
                context.image_brain, context.mode, prompt, evidence, image,
                on_event=context.on_event, stage_id=command.subtask_id,
            )
            decisions.append({"frame_number": frame, "phase": phase, "verdict": verdict})
            if verdict == "unknown":
                context.emit("skill_decision", {
                    "stage_id": command.subtask_id, "decision": "stop_unknown",
                    "reason": f"phase={phase}, VLM 返回 unknown，停止并阻断下游",
                })
                return finish("stage_unverified", "视觉证据不足，不发运动或旋转")

        if phase == initial:
            geom_err = install_vision.axis_errors(evidence) if kind == "vision_right_seat" else None
            geom_text = (f", 同轴误差 angle={geom_err[0]:.2f}° lateral={geom_err[1]:.2f}mm"
                         if geom_err is not None else "")
            if verdict == "confirmed" and (kind != "vision_right_seat" or install_vision.coaxial(evidence)):
                context.emit("skill_decision", {
                    "stage_id": command.subtask_id, "decision": "confirmed",
                    "reason": (
                        f"phase={phase}, 左腕 grasp 确认夹牢 -> 授权下游执行" if grasp else
                        f"phase={phase}, VLM=confirmed{geom_text} -> 校验通过，授权下游执行"
                    ),
                })
                context.world.vision_authorizations[command.subtask_id] = token
                return finish("ok")
            if attempts >= VISION_RETRIES:
                return finish("alignment_unresolved", "当前阶段已达到局部调整上限")
            # A positive image alone does not establish a safe exit when the
            # right drill's geometry is unavailable.
            if (kind == "vision_right_seat" and verdict == "confirmed"
                    and install_vision.axis_errors(evidence) is None):
                return finish("stage_unverified", "无法用标定几何复核同轴")
        elif verdict != "confirmed" or evidence.get("axially_clear") is not True:
            return finish("alignment_unresolved", "退出后视野不足或未确认完全脱离")

        operation = VISION_OPERATIONS[kind][phase][0]
        if phase == "aligned":
            ready = evidence.get("alignment_ready")
            if type(ready) is not bool:
                return finish("alignment_unresolved", "未收到修姿完成状态")
            if ready:
                operation = "reinsert"
        if operation == "align_pose" and adjustments >= VISION_ALIGNMENT_STEPS:
            return finish("alignment_unresolved", "本段已达到逐步修姿上限")
        if evidence.get(f"safe_to_{operation}") is not True:
            return finish("alignment_unresolved", f"{operation} 未通过机器人现场检查")
        if operation == "retract" and not install_vision.axial_exit(evidence):
            return finish("alignment_unresolved", "未确认按进给反方向且保持姿态退出")
        if operation in {"align_pose", "reinsert"} and not install_vision.bounded_alignment(evidence):
            return finish("alignment_unresolved", "无标定修姿量或已超出原感知目标的修正范围")
        if operation == "reinsert" and kind == "vision_right_seat" and not install_vision.coaxial(evidence):
            return finish("alignment_unresolved", "复插前钻头尚未同轴")

        context.emit("skill_decision", {
            "stage_id": command.subtask_id, "decision": operation,
            "reason": f"phase={phase}, VLM={verdict} -> 触发局部恢复动作 {operation}",
        })
        motion = context.control.call(
            "act_tile_stage", {"operation": operation, "arm": command.arm,
                               "end_effector": command.end_effector, "after": token},
            command, scene_token=token,
        )
        trace.append(motion)
        if motion.phase != "success":
            return finish("motion_uncertain", motion.message)
        if phase == initial:
            attempts += 1
        if operation == "align_pose":
            adjustments += 1
        after = token
        phase = next_phase[operation]


def home_arms(command: SubtaskCommand, context: SkillContext) -> ExecutionReport:
    homed = context.control.call("home_arms", {"arms": list(command.params.get("arms") or ["left", "right"])}, command)
    observations = {"homed": homed.phase in {"success", "planned"}, "image_paths": []}
    return _finish(command, [homed], observations, force_phase=homed.phase, status=homed.status)


SKILLS: dict[str, SkillFn] = {
    "perceive_holes": perceive_holes,
    "drill_seat": drill_seat,
    "drill_turn": drill_turn,
    "catch_with_tray": catch_with_tray,
    "pick_place": pick_place,
    "prethread": prethread,
    "home_arms": home_arms,
    "scene_act": scene_act,
    "tile_stage": tile_stage,
}


def tool_step_mm(offset: dict[str, Any], step_mm: float = 2.0) -> dict[str, float] | None:
    """Turn the model's direction into one tool-frame step of the requested length."""
    values = [float(offset.get(axis, 0.0)) for axis in ("x", "y", "z")]
    length = math.sqrt(sum(value * value for value in values))
    if length < 1e-4 or step_mm <= 0:
        return None
    scale = float(step_mm) / length
    return {axis: values[index] * scale for index, axis in enumerate(("x", "y", "z"))}


def _image_list(report: ExecutionReport, seat_image: str) -> list[str]:
    images = []
    result = report.observations.get("result_image")
    if result:
        images.append(str(result))
    if seat_image:
        images.append(seat_image)
    return images


def _attach_images(report: ExecutionReport) -> None:
    image = report.observations.get("result_image")
    if image:
        report.observations["image_paths"] = [str(image)]


def _base(command: SubtaskCommand, **kwargs: Any) -> ExecutionReport:
    payload = dict(
        task_id=command.task_id,
        subtask_id=command.subtask_id,
        skill_id=command.skill_id,
        phase="failed",
        success=False,
        status="tool_failed",
    )
    payload.update(kwargs)
    return ExecutionReport(**payload)


def _finish(
    command: SubtaskCommand,
    trace: list[ExecutionReport],
    observations: dict[str, Any],
    force_phase: str | None = None,
    status: str | None = None,
    message: str = "",
) -> ExecutionReport:
    phase = force_phase or "success"
    if phase not in {"blocked", "failed", "rolled_back"} and any(item.phase == "planned" for item in trace):
        phase = "planned"
    if phase == "planned":
        observations = {**observations, "planned_effect": True, "physically_done": False}
        status = "dry_run"
    elif phase == "success":
        observations = {**observations, "physically_done": True}
        status = status or "ok"
    report = _base(
        command,
        phase=phase,
        success=phase == "success",
        status=status or phase,
        error_code="" if phase in {"success", "planned"} else (status or phase),
        message=message,
        observations=observations,
        tool_trace=[_slim(item) for item in trace],
        errors=[] if phase in {"success", "planned"} else [status or phase],
    )
    return report


def _slim(report: ExecutionReport) -> dict[str, Any]:
    tool = ""
    if report.tool_trace:
        tool = str(report.tool_trace[-1].get("tool") or "")
    return {"tool": tool, "phase": report.phase, "status": report.status, "message": report.message}
