"""Ordered unscrew steps taken from grasp_drill.py's taught trajectory.

A motion step is one UDP session: connect, continue from the live joints,
release. Perception and decisions do not open that socket.
"""

from __future__ import annotations


def _motion(step_id: str, arm: str, note: str) -> dict:
    return {"id": step_id, "kind": "motion", "arm": arm, "note": note}


def _sense(step_id: str, camera: str, note: str) -> dict:
    return {"id": step_id, "kind": "perception", "camera": camera, "mode": "holes", "note": note}


def _decide(step_id: str, note: str) -> dict:
    return {"id": step_id, "kind": "decide", "note": note}


def unscrew_steps() -> list[dict]:
    """The sequence printed by grasp_drill, one action at a time."""
    steps: list[dict] = []
    for index in range(1, 4):
        steps.append(_motion(f"right_approach_{index}", "right", f"上孔接近{index}，左臂不动"))
    steps.append(_motion("left_tray_1", "left", "右臂到第 3 点后，左臂才开始抓托盘"))
    steps.append(_sense("head_tiles", "head", "第 3 点给瓦片编号"))
    for index in range(2, 5):
        steps.append(_motion(f"left_tray_{index}", "left", f"左臂托盘{index}"))
    steps.append(_decide("choose_tile", "看编号结果，选定要拆的瓦片"))
    steps.append(_motion("left_tray_5", "left", "选定瓦片后继续托盘5"))
    steps.append(_motion("right_approach_4", "right", "上孔接近4"))
    steps.append(_motion("left_tray_6", "left", "左臂托盘6，到点后闭合夹爪"))
    steps.append(_motion("left_tray_7", "left", "左臂托盘7，夹爪保持闭合"))
    steps.append(_motion("right_approach_5", "right", "上孔接近5"))
    for index in range(8, 11):
        steps.append(_motion(f"left_tray_{index}", "left", f"左臂托盘{index}"))
    steps.append(_motion("right_approach_6", "right", "上孔接近6，第 6 点看孔心"))
    steps.append(_sense("wrist_holes", "right", "第 6 点右臂相机 holes，只用孔心"))
    steps.append(_decide("seat_upper", "上孔对齐才继续，否则一次 2 mm 微调"))
    for index in (11, 12):
        steps.append(_motion(f"left_tray_{index}", "left", f"左臂托盘{index}"))
    steps.append(_motion("right_approach_7", "right", "上孔接近7"))
    steps.append(_motion("right_approach_8", "right", "上孔接近8"))
    steps.append(_motion("upper_face", "right", "上孔正对的示教关节"))
    steps.append(_decide("align_upper", "看塞入图，未对齐则微调，对齐后才推进"))
    steps.append(_motion("upper_insert", "right", "沿钻头推进到上孔，不用孔的姿态角"))
    steps.append(_motion("upper_loosen", "right", "对齐后逆时针转电钻 3 秒"))
    steps.append(_motion("upper_exit", "right", "上孔退出"))
    steps.append(_motion("lower_face", "right", "下孔正对的示教关节"))
    steps.append(_decide("align_lower", "下孔同样先判断再推进"))
    steps.append(_motion("lower_insert", "right", "沿钻头推进到下孔"))
    steps.append(_motion("lower_loosen", "right", "下孔逆时针转电钻 3 秒"))
    steps.append(_motion("lower_exit", "right", "下孔退出"))
    for index in range(1, 4):
        steps.append(_motion(f"right_return_{index}", "right", f"返回{index}"))
    for index in range(1, 3):
        steps.append(_motion(f"left_return_{index}", "left", f"左臂撤回{index}"))
    return steps


def motion_ids() -> list[str]:
    return [step["id"] for step in unscrew_steps() if step["kind"] == "motion"]
