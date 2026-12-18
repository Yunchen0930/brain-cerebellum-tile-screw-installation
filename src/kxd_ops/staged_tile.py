"""Staged tile workflow. The station owns robot motion and evidence acquisition."""

from __future__ import annotations

import math
from typing import Any

from .grasp_schedule import unscrew_steps


PROCESS_ID = "tile_replace_staged"
INSTALL_21_PROCESS_ID = "tile_install_from_21_staged"
INSTALL_RIGHT_PROCESS_ID = "tile_install_right_vision"
INSTALL_RIGHT_POINT21_ID = "tile_install_right_point21"
STAGED_PROCESS_IDS = frozenset({PROCESS_ID, INSTALL_21_PROCESS_ID, INSTALL_RIGHT_PROCESS_ID,
                                INSTALL_RIGHT_POINT21_ID})
CORRECTION_MM = 2.0
MAX_CORRECTIONS = 2
VISION_RETRIES = 2
VISION_ALIGNMENT_STEPS = 3
VISION_OPERATIONS = {
    "vision_grasp": {"lift_40": ("retry_grasp",)},
    "vision_left_seat": {"outside": ("align_pose", "reinsert", "restart_servo", "return_servo"),
                         "at_insert": ("retract",)},
    "vision_right_seat": {"at_insert": ("retract",), "withdrawn": ("align_pose",),
                          "aligned": ("align_pose", "reinsert")},
}


def build_process(*, install_from_21: bool = False, install_right: bool = False,
                  point21_only: bool = False) -> dict[str, Any]:
    stages: list[dict[str, Any]] = []

    def add(name: str, goal: str, arm: str, kind: str = "action", hole: str = "", **params: Any) -> None:
        previous = stages[-1]["id"] if stages else None
        effector = {"left": "rgd_gripper", "right": "rs00_drill"}.get(arm, "none")
        stages.append({
            "id": name, "goal": goal, "arm": arm, "end_effector": effector,
            "skill_id": "tile_stage",
            "depends_on": [previous] if previous else [],
            "preconditions": [f"fact:{previous}"] if previous else [],
            "params": {"stage_kind": kind, "hole": hole, **params},
            "completion": {"type": "tile_stage_verified", "fact": name},
        })

    if point21_only:
        add("right_install_point_23", "只验证左臂第 23 点，夹爪保持原状态", "left")
        return {"process_id": INSTALL_RIGHT_POINT21_ID, "keywords": ["第21点"], "stages": stages}

    if install_right:
        def segment(name: str, goal: str, arm: str, kind: str = "action", hole: str = "",
                    **params: Any) -> None:
            add(f"right_install_{name}", goal, arm, kind, hole, **params)

        def left_screw(number: int, hole: str, label: str) -> None:
            segment(f"locate_screw_{number}", f"左腕识别工作台并确认 {number} 号螺钉", "left", "check", hole)
            segment(f"pick_{number}_lift_40", f"按 {number} 号路径抓取、调整并竖直抬升 40 mm", "left", hole=hole)
            segment(f"verify_grasp_{number}", f"左腕在 40 mm 点用 grasp 感知确认 {number} 号螺钉是否夹牢",
                    "left", "vision_grasp", hole, screw=number)
            segment(f"look_left_{hole}", f"沿原路径到左腕瓦片观察位，准备定位{label}", "left", hole=hole,
                    guarded_by=f"right_install_verify_grasp_{number}")
            if hole == "upper":
                segment("select_tile", "用左腕识别瓦片，等待操作员选择并锁定实体目标", "left", "select_tile")
            else:
                segment("verify_left_lower_tile", "用左腕重识别已选瓦片，确认下孔属于同一实体",
                        "left", "check", hole, match_selected_tile=True)
            segment(f"face_{hole}", f"用已选瓦片图正对{label}，不再重拍",
                    "both" if hole == "lower" else "left", hole=hole)
            segment(f"insert_screw_{hole}", f"停在{label}外，准备按 align 误差调整", "left", hole=hole)
            segment(f"seat_screw_{hole}", f"停稳后按 align 误差调整{label}，对齐后推进旋入并松爪",
                    "left", "vision_left_seat", hole, screw=number)
            segment(f"rotate_screw_{hole}", f"入孔确认后保持{label}的推进结果", "left",
                    hole=hole, guarded_by=f"right_install_seat_screw_{hole}")
            segment(f"retreat_left_{hole}", f"左爪松开并回到{label}正对位", "left", hole=hole)

        def right_drill(hole: str, label: str) -> None:
            segment(f"approach_drill_{hole}", f"根据右腕同一瓦片的感知结果无旋转接近并试入{label}", "right", hole=hole)
            segment(f"seat_drill_{hole}", f"检查钻头是否进入{label}螺钉槽并与螺钉同轴",
                    "right", "vision_right_seat", hole)
            segment(f"tighten_{hole}", f"钻头入槽和同轴均确认后才拧紧{label}", "right",
                    hole=hole, guarded_by=f"right_install_seat_drill_{hole}")
            segment(f"retreat_drill_{hole}", f"电钻停止后退出{label}并回右臂观察位", "right", hole=hole)

        # Match play_left_arm_right START_INDEX=1: walk taught points before the screw look.
        for point in range(1, 23):
            segment(f"point_{point}", f"按示教走第 {point} 点",
                    "both" if point >= 11 else "left")
        segment("point_23", "按示教走到第 23 点（螺钉观察位）并设置夹爪", "left")
        left_screw(4, "upper", "上孔")
        for point in (24, 25, 26):
            segment(f"point_{point}", f"走安装第 {point} 点", "both" if point == 26 else "left")
        segment("verify_right_holes", "右腕识别并匹配左腕已选瓦片的上下孔位姿", "right", "check",
                match_selected_tile=True)
        right_drill("upper", "上孔")
        left_screw(1, "lower", "下孔")
        segment("lower_return_before_22", "下孔松爪后先到第 22 点前的过渡位", "left")
        segment("lower_return_22", "左臂回第 22 点，右臂回感知观察位", "both")
        right_drill("lower", "下孔")
        return {"process_id": INSTALL_RIGHT_PROCESS_ID, "keywords": ["瓦片", "安装"], "stages": stages}

    if install_from_21:
        # Point 21 triggers the upper screw workflow before points 22–24.
        # Point 24 moves both arms and triggers the right camera workflow.
        add("install_point_21", "瓦片已放好、起始状态确认后，左臂到第 21 点并设置夹爪", "left")
        add("verify_install_workbench", "左腕识别工作台，确认上孔用第 4 号螺钉", "left", "check", "upper")
        add("hold_screw_upper", "抓取第 4 号螺钉并按左腕感知接近目标瓦片上孔", "left", hole="upper")
        add("install_insert_upper", "沿上孔轴受限推进，不旋转；验证推进到检查位", "left", hole="upper")
        add("seat_screw_upper", "确认上孔入孔，允许时每次纠偏 2 mm 后重新检查", "left", "align", "upper")
        add("prethread_upper", "确认上孔入孔后预拧两圈并验证", "left", "prethread", "upper")
        add("retreat_left_upper", "左臂松爪后从上孔撤离", "left", hole="upper")
        add("install_point_22", "左臂到第 22 点并确认夹爪状态", "left")
        add("install_point_23", "左臂到第 23 点并确认夹爪状态", "left")
        add("install_point_24", "双臂到第 24 点，确认左臂让位和右臂观察位", "both")
        add("verify_install_right_holes", "右腕识别同一目标瓦片的上孔和下孔", "right", "check")
        for hole, label in (("upper", "上孔"), ("lower", "下孔")):
            if hole == "lower":
                add("hold_screw_lower", "左臂抓取第 1 号螺钉并接近目标瓦片下孔", "left", hole=hole)
                add("install_insert_lower", "沿下孔轴受限推进，不旋转；验证推进到检查位", "left", hole=hole)
                add("seat_screw_lower", "确认下孔入孔，允许时每次纠偏 2 mm 后重新检查", "left", "align", hole)
                add("prethread_lower", "确认下孔入孔后预拧两圈并验证", "left", "prethread", hole)
                add("install_release_lower", "左爪松开下孔螺钉，确认释放后再撤离", "left", hole=hole)
                for point in (22, 23, 24):
                    add(f"install_lower_return_{point}", f"左臂按下孔回程走第 {point} 点，右臂保持",
                        "left", hole=hole)
            add(f"approach_tighten_{hole}", f"右钻接近{label}", "right", hole=hole)
            add(f"verify_tighten_seat_{hole}", f"确认右钻已在{label}就位", "right", "check", hole)
            add(f"tighten_{hole}", f"拧紧{label}并验证", "right", hole=hole)
            add(f"retreat_tighten_{hole}", f"右臂从{label}退回观察位", "right", hole=hole)
        return {"process_id": INSTALL_21_PROCESS_ID, "keywords": ["瓦片", "安装"], "stages": stages}

    for step in unscrew_steps():
        name, kind = step["id"], step["kind"]
        arm = step.get("arm") or step.get("camera") or "head"
        # The early checkpoint at approach 6 only locates holes. Seating must
        # be confirmed AFTER insertion and immediately before the drill turns.
        if name == "seat_upper":
            add("locate_upper", "根据腕部画面定位上螺孔", "right", "check", "upper")
            continue
        if name in {"upper_loosen", "lower_loosen"}:
            hole = name.split("_")[0]
            add(f"verify_{hole}_drill_seat", "确认钻头已入孔，才允许拧松", "right", "check", hole)
        if name.startswith("align_"):
            add(name, "确认钻头与孔轴对齐，尚未推进", "right", "check", name.split("_")[-1])
        else:
            hole = name.split("_")[0] if name.startswith(("upper_", "lower_")) else ""
            add(name, step["note"], arm, "action" if kind == "motion" else "check", hole)
        if name == "left_tray_6":
            add("grip_tray", "闭合左夹爪并确认托盘抓牢", "left")

    # The historical split table ended at return 2. The current robot script
    # has eleven return poses and releases the tray only at pose 9.
    for point in range(3, 12):
        add(f"left_return_{point}", f"左臂返回托盘示教点 {point}", "left")
        if point == 9:
            add("release_tray", "在托盘返回第 9 点打开夹爪并确认释放", "left")
    add("verify_old_tile_removed", "确认旧瓦片和拆下的螺钉已移走", "head", "check")
    add("pick_new_tile", "抓取新瓦片", "left")
    add("place_new_tile", "把新瓦片放到安装位置并确认到位", "left")
    for hole, label in (("upper", "上孔"), ("lower", "下孔")):
        add(f"hold_screw_{hole}", f"抓取螺钉并接近{label}，保持夹持", "left", hole=hole)
        add(f"seat_screw_{hole}", f"检查{label}入孔；只在确认可纠偏时，每次移动 2 mm 后重新检查",
            "left", "align", hole)
        add(f"prethread_{hole}", f"再次确认{label}入孔，预拧两圈并验证", "left", "prethread", hole)
        # The installed recipe tightens the upper screw before the left arm
        # goes back for the lower screw. Do not reorder the two arm roles.
        add(f"retreat_left_{hole}", f"左臂松爪后按现场路径撤离{label}并确认让位", "left", hole=hole)
        add(f"approach_tighten_{hole}", f"右臂接近并就位：{label}", "right", hole=hole)
        add(f"verify_tighten_seat_{hole}", f"确认右侧钻头已与{label}螺钉就位", "right", "check", hole)
        add(f"tighten_{hole}", f"拧紧{label}并验证", "right", hole=hole)
        add(f"retreat_tighten_{hole}", f"右臂从{label}退出到已示教停靠位", "right", hole=hole)
    add("home_both", "双臂按已示教路线归位", "both")
    return {"process_id": PROCESS_ID, "keywords": ["瓦片", "拆装"], "stages": stages}


def required_operations(process: dict) -> dict[str, list[str]]:
    extra = {"action": ["apply"], "prethread": ["apply"], "check": [], "select_tile": [], "align": ["correct"]}
    extra.update({kind: list(dict.fromkeys(op for ops in phases.values() for op in ops))
                  for kind, phases in VISION_OPERATIONS.items()})
    return {
        stage["id"]: ["inspect", *extra[stage["params"]["stage_kind"]]]
        for stage in process["stages"]
    }


def unbound_operations(process: dict, supported: dict) -> dict[str, list[str]]:
    missing = {}
    for stage, required in required_operations(process).items():
        offered = supported.get(stage)
        absent = [op for op in required if not isinstance(offered, list) or op not in offered]
        if absent:
            missing[stage] = absent
    return missing


def correction_offset(value: Any) -> dict[str, float] | None:
    """Normalize a calibrated tool-frame direction, never a pixel offset."""
    axes = ("x", "y", "z")
    if not isinstance(value, dict) or set(value) != set(axes):
        return None
    vec = [value[axis] for axis in axes]
    if not all(type(v) in (float, int) for v in vec):
        return None
    try:
        norm = math.hypot(*vec)
    except OverflowError:
        return None
    if not math.isfinite(norm) or norm < 1e-6:
        return None
    return {axis: (v / norm) * CORRECTION_MM for axis, v in zip(axes, vec)}
