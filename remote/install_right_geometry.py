"""Geometry for the installed point-21 recipe. Poses are in metres."""

import math
import xml.etree.ElementTree as ET

import numpy as np


def direction(value):
    a = np.asarray(value, dtype=float)
    if a.shape != (3,) or not np.isfinite(a).all() or np.linalg.norm(a) < 1e-8:
        raise RuntimeError("invalid measured axis")
    return a / np.linalg.norm(a)


def rotate_about(axis, angle):
    x, y, z = direction(axis)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * (cross @ cross)


def align_tool(rotation, target_axis):
    a, b = direction(rotation[:, 2]), direction(target_axis)
    axis = np.cross(a, b)
    angle = math.atan2(np.linalg.norm(axis), float(a @ b))
    if angle >= math.pi / 2:
        raise RuntimeError("perceived inward axis is inconsistent with the taught facing pose")
    return rotation if angle < 1e-8 else rotate_about(axis, angle) @ rotation


def shift(pose, axis, distance_m):
    result = np.array(pose, dtype=float, copy=True)
    result[:3, 3] += direction(axis) * distance_m
    return result


def _fixed_origin(root, joint_name):
    joint = root.find(f"./joint[@name='{joint_name}']")
    if joint is None or joint.attrib.get("type") != "fixed":
        raise RuntimeError(f"missing reviewed arm mount {joint_name}")
    origin = joint.find("origin")
    pose = np.eye(4)
    roll, pitch, yaw = map(float, origin.attrib["rpy"].split())
    pose[:3, :3] = rotate_about((0, 0, 1), yaw) @ rotate_about((0, 1, 0), pitch) @ rotate_about((1, 0, 0), roll)
    pose[:3, 3] = list(map(float, origin.attrib["xyz"].split()))
    return joint.find("parent").attrib["link"], pose


def right_from_left(urdf_path):
    """Nominal rigid mount transform: association only, not tip-level alignment."""
    root = ET.parse(urdf_path).getroot()
    left_parent, left = _fixed_origin(root, "joint_left")
    right_parent, right = _fixed_origin(root, "joint_right")
    if left_parent != right_parent:
        raise RuntimeError("left and right arm mount frames do not share the expected parent")
    return np.linalg.inv(right) @ left


# Real Marvin M6S-Lite dual-arm mount transform (Base_R <- Base_L).
# marvin_dual_arm.urdf.xacro carries the older M6 torso spacing (333.0 mm),
# whereas the physical M6S-Lite mounts Base_L and Base_R back-to-back ~94 mm
# apart. Measured across 4 overlapping tiles (8 screw holes, max residual
# 4.5 mm; adjacent tiles are ~59 mm apart). Used for cross-arm tile
# association only; right-arm positioning always uses right-camera poses.
M6S_LITE_RIGHT_FROM_LEFT_XYZ_M = (0.00394, -0.00179, -0.09412)


def m6s_lite_right_from_left():
    """Calibrated M6S-Lite rigid transform Base_R <- Base_L for tile association."""
    pose = np.diag([1.0, -1.0, -1.0, 1.0])
    pose[:3, 3] = M6S_LITE_RIGHT_FROM_LEFT_XYZ_M
    return pose


def unique_match(target, candidates, max_error_m=0.025, min_margin_m=0.010):
    """Both holes must agree; do not identify a tile by camera-local rank."""
    if not candidates:
        raise RuntimeError("no tile pair in the current camera view")
    roles = ("upper", "lower")
    def score(candidate):
        return max(float(np.linalg.norm(np.asarray(target[r])[:3, 3] - candidate[r][:3, 3])) for r in roles)
    ranked = sorted(((score(item), index) for index, item in enumerate(candidates)))
    if (ranked[0][0] > max_error_m or (len(ranked) > 1 and ranked[1][0] - ranked[0][0] < min_margin_m)):
        detail = f"closest={ranked[0][0] * 1000:.1f}mm"
        if len(ranked) > 1:
            detail += f", second={ranked[1][0] * 1000:.1f}mm"
        raise RuntimeError(f"cannot associate the selected physical tile unambiguously ({detail})")
    return candidates[ranked[0][1]]


def adjust_clearance(current, desired, feed_axis, anchor):
    """One bounded repair in free space; never add insertion travel here."""
    feed = direction(feed_axis)
    delta = (desired[:3, 3] - current[:3, 3])
    delta -= (delta @ feed) * feed
    distance = float(np.linalg.norm(delta))
    if np.linalg.norm(desired[:3, 3] - anchor[:3, 3]) > 0.006:
        raise RuntimeError("corrected target leaves the original installation envelope")
    result = np.array(current, copy=True)
    result[:3, 3] += delta * min(1.0, 0.002 / max(distance, 1e-12))
    a, b = direction(current[:3, 2]), direction(desired[:3, 2])
    axis = np.cross(a, b)
    angle = math.atan2(np.linalg.norm(axis), float(a @ b))
    if angle > math.radians(6.0):
        raise RuntimeError("requested angle leaves the original installation envelope")
    applied = min(angle, math.radians(2.0))
    if applied > 1e-8:
        result[:3, :3] = rotate_about(axis, applied) @ current[:3, :3]
    return result, min(distance * 1000, 2.0), math.degrees(applied)


def align_command(payload, advance=False, seat_gap_mm=25.0, *, abort_lateral_mm=12.0,
                  abort_angle_deg=15.0, abort_gap_mm=35.0, step_m=0.004, step_deg=3.0):
    """One near-hole step, matching the audited script's align decision.

    Returns ``("done"|"retry"|"abort"|"move", detail)``. Axis and lateral error
    are removed before any forward motion. Depth then uses the camera step,
    never backs the screw out, and treats a gap at or below ``seat_gap_mm`` as seated.
    """
    if not isinstance(payload, dict) or payload.get("mode") != "align":
        return "abort", "结果不是 align"
    if not payload.get("ok") or not payload.get("stable", False):
        raw = str(payload.get("error") or "align 失败")
        extra = str(payload.get("error_detail") or "")
        note = raw if not extra else f"{raw}（{extra}）"
        if raw in ("帧间不稳", "未捕获") or raw.startswith("unstable:"):
            return "retry", note
        return "abort", note
    try:
        err = payload["err_screw_frame"]
        lateral = float(err["lateral_mm"])
        angle = float(err["angle_deg"])
        gap = float(err["gap_mm"])
        delta = payload["delta_screw_frame"]
        xyz = np.asarray(delta["xyz_with_step_m" if advance else "xyz_m"], dtype=float).reshape(3).copy()
        rot = np.asarray(delta["rotvec_rad"], dtype=float).reshape(3).copy()
        seat_gap_mm = float(seat_gap_mm)
    except (KeyError, TypeError, ValueError):
        return "abort", "align 结果缺少误差或增量"
    if (not np.isfinite(lateral) or not np.isfinite(angle) or not np.isfinite(gap)
            or not np.isfinite(xyz).all() or not np.isfinite(rot).all() or not np.isfinite(seat_gap_mm)):
        return "abort", "align 误差不是有限数"
    if (lateral > abort_lateral_mm or angle > abort_angle_deg or gap > abort_gap_mm or gap < -seat_gap_mm):
        return "abort", f"偏差过大：横向 {lateral:.2f} mm，夹角 {angle:.2f}°，间隙 {gap:.2f} mm"
    seated = gap <= seat_gap_mm
    if payload.get("converged") and (not advance or seated):
        return "done", ""
    if advance and payload.get("converged"):
        xyz[2] = min(max(float(xyz[2]), 0.0), step_m)
    else:
        xyz[2] = 0.0
    scaled = False
    lateral_step = float(np.linalg.norm(xyz[:2]))
    if lateral_step > step_m:
        xyz[:2] *= step_m / lateral_step
        scaled = True
    angle_rad = float(np.linalg.norm(rot))
    limit = math.radians(step_deg)
    if angle_rad > limit:
        rot *= limit / angle_rad
        scaled = True
    travel = float(np.linalg.norm(xyz))
    turn = math.degrees(float(np.linalg.norm(rot)))
    if travel < 0.00015 and turn < 0.15:
        if payload.get("converged") and (not advance or seated):
            return "done", ""
        return "abort", "对准增量已经小于 0.15 mm，视觉仍未收敛"
    return "move", (xyz, rot, scaled, lateral, angle, gap)
