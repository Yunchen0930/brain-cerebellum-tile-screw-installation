"""Seat the flange-mounted RS00 drill in a perceived screw hole.

The vision node must already be running. This process owns the Marvin SDK and
the drill's CANopen SDO, so stop teleop, MarvinPlatform, and rs00_torque_node
first. Bring can1 up before starting. The drill is already on the right flange,
so there is no dexterous hand and no grasp motion.

The right arm follows the taught coarse joint path up to each hole. That
teaching is the yellow number the operator types, not the detector's tile id.
Point 8 is the look pose. Each hole starts at its taught facing joints. The
drill tip in the flange is about [3, 6, 154] mm. Vision supplies the hole
position only; the flange keeps that facing rotation, slides onto the hole,
and advances along the drill.
Joint 6 keeps the ±60° joint box and has no extra 58°
cap. A jump in tracking error stops the line and does not start the drill.
Before the holes, the left arm is placed at
110.781, -72.962, -87.916, -13.224, -6.778, 16.730, 6.469 and then does not move.
"""
import argparse
import importlib.util
import json
import os
import select
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

CALIB_DIR = Path("/home/ubuntu/marvin/手眼标定/data/d405_right_262622275009")
HOLE_EYE = Path("/home/ubuntu/marvin/手眼标定/data/d405_right_262622275009_k02/result.json")
HEAD_EYE = Path("/home/ubuntu/marvin/手眼标定/data/d435i_head_262722070821_right_base/result.json")
RESULT_IMAGE_DIR = Path("/home/ubuntu/ganzhi/kexuedao_deploy_20261111/data/result_images")
CHOICE_IMAGE = Path("/tmp/grasp_drill_tiles.jpg")
INSERT_VEL_MM_S = 5.0
INSERT_ACC_MM_S2 = 20.0
PLAN_RATIO = 0.1
# Yellow number on the head result image. Detector ids such as T4 are not stable.
TAUGHT_CHOICE = 3


class MountedRs00:
    """Edge-triggered stand-in for the old finger switch. The motor stays off until seated."""

    def __init__(self, drill):
        self.drill = drill
        self._drill_pressed = False
        self._armed = False
        self._close_blocked = False

    def command(self, _value):
        if self._drill_pressed:
            self.drill.stop()
            self._drill_pressed = False

    def status(self):
        return {"fault": 0}

    def service(self, _status):
        return None

    def set_drill_pressed(self, pressed):
        if not pressed:
            self._armed = True
            return
        if not self._armed:
            return
        self._armed = False
        if self.drill._running:
            self.drill.stop()
        else:
            self.drill._start()
        self._drill_pressed = bool(self.drill._running)

    def close(self):
        self.drill.close()


def transform(rotation, translation):
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = translation
    return pose


def pose_from_xyz_quat(xyz, quat_xyzw):
    x, y, z, w = [float(v) for v in quat_xyzw]
    norm = np.sqrt(x * x + y * y + z * z + w * w)
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("Quaternion is not finite")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    rotation = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    return transform(rotation, np.asarray(xyz, dtype=float))


def load_hole_eye(path):
    """Right-wrist eye used only to place perceived screw holes in the arm base."""
    with open(path) as stream:
        eye = json.load(stream)
    if eye.get("camera") != "wrist_cam" or eye.get("mode") != "eye_in_hand":
        raise ValueError(f"{path} is not the right-wrist eye-in-hand result")
    if "T_flange_cam" not in eye:
        raise ValueError(f"{path} has no T_flange_cam")
    return load_matrix(eye["T_flange_cam"]), str(eye.get("method", ""))


def load_head_eye(path):
    """Head camera in the right-arm base. It names holes; it does not place the bit."""
    with open(path) as stream:
        eye = json.load(stream)
    if eye.get("camera") != "d435" or eye.get("mode") != "bridge_via_wrist":
        raise ValueError(f"{path} is not the head camera bridged into the right-arm base")
    if "T_base_cam" not in eye:
        raise ValueError(f"{path} has no T_base_cam")
    spread = eye.get("station_spread") or {}
    return load_matrix(eye["T_base_cam"]), spread


def load_matrix(value):
    if isinstance(value, dict):
        value = value["matrix"]
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("Expected a finite 4x4 matrix")
    return matrix


def grasp_poses(flange, flange_cam, cam_tag, tag_flange, retreat_m):
    """Return the grasp flange pose and the pose retreated along the camera axis."""
    if not np.isfinite(retreat_m) or retreat_m <= 0:
        raise ValueError("Retreat distance must be positive")
    for name, pose in (("flange", flange), ("flange_cam", flange_cam),
                       ("cam_tag", cam_tag), ("tag_flange", tag_flange)):
        pose = np.asarray(pose)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError(f"{name} must be a finite 4x4 pose")
    base_tag = flange @ flange_cam @ cam_tag
    grasp = base_tag @ tag_flange
    camera_forward = flange_cam[:3, 2]
    camera_forward = camera_forward / np.linalg.norm(camera_forward)
    retreat = np.eye(4)
    retreat[:3, 3] = -float(retreat_m) * camera_forward
    return grasp, grasp @ retreat


def tag_pose_from_result(payload, tag):
    if not payload.get("ok") or payload.get("mode") != tag:
        raise RuntimeError(f"Perception is not a successful {tag} detection: {payload.get('error')}")
    items = [item for item in payload.get("items", []) if item.get("id") == tag and item.get("ok")]
    if len(items) != 1:
        raise RuntimeError(f"Expected one successful {tag} item, got {len(items)}")
    item = items[0]
    return pose_from_xyz_quat(item["xyz_m"], item["quat_xyzw"]), float(payload["stamp_sec"])


def _call_ik(kine, ik_type, target_row, reference):
    problem = ik_type()
    problem.set_input_ik_target_tcp(target_row)
    problem.set_input_ik_ref_joint([float(v) for v in reference])
    problem.set_input_ik_zsp_type(0)
    return kine.ik(problem)


def _accepted_joints(solved, kine, pose_m):
    """Return the solver's selected joints when that branch is drivable."""
    if not solved:
        return None
    if solved.get_output_is_out_range() or solved.get_output_is_jnt_exd() or any(solved.get_output_is_deg()):
        return None
    joints = [float(v) for v in solved.get_output_ret_joint()]
    if len(joints) != 7 or not np.isfinite(joints).all() or abs(joints[3]) < 0.5:
        return None
    check = np.asarray(kine.fk(joints), dtype=float)
    if check.shape != (4, 4) or not np.isfinite(check).all():
        return None
    check[:3, 3] /= 1000.0
    translation = np.linalg.norm(check[:3, 3] - pose_m[:3, 3]) * 1000.0
    cosine = np.clip((np.trace(check[:3, :3].T @ pose_m[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)
    rotation = np.rad2deg(np.arccos(cosine))
    if translation > 2.0 or rotation > 1.0:
        return None
    return joints


def _seeds_inside_limits(solved, reference):
    """Other analytical solutions, folded into the common joint limits.

    The reported joint-7 limit is tightened for the selected joint 6. A
    different solution is checked again by the solver.
    """
    low = [float(v) for v in solved.get_output_run_lmt_negative()]
    high = [float(v) for v in solved.get_output_run_lmt_positive()]
    low[6] = min(low[6], -90.0)
    high[6] = max(high[6], 90.0)
    raw = solved.get_output_all_joint()
    seeds = []
    for index in range(int(solved.get_output_result_num())):
        row = [float(v) for v in raw[index * 8:index * 8 + 7]]
        if len(row) != 7 or not np.isfinite(row).all():
            continue
        shifted = []
        for joint, value in enumerate(row):
            choices = [value + turn for turn in (-360.0, 0.0, 360.0)
                       if low[joint] - 1e-6 <= value + turn <= high[joint] + 1e-6]
            if not choices:
                shifted = None
                break
            shifted.append(min(choices, key=lambda choice: abs(choice - reference[joint])))
        if shifted is None or abs(shifted[3]) < 0.5:
            continue
        seeds.append(shifted)
    return seeds


def _finite_joints(values, label):
    joints = [float(v) for v in values]
    if len(joints) != 7 or not np.isfinite(joints).all() or abs(joints[3]) < 0.5:
        raise RuntimeError(f"{label} must be 7 finite degrees with joint 4 away from 0, got {values}")
    return joints


def solve_flange(kine, ik_type, pose_m, reference_deg, extra_references=()):
    """Inverse kinematics to a flange pose. SDK distances are millimetres.

    The arm angle follows the reference joints. The branch nearest the live
    arm can sit past a limit while the taught posture still reaches the same
    flange. A drivable solution is preferred, and among those the one closest
    to the live arm.
    """
    reference = _finite_joints(reference_deg, "IK reference")
    references = [reference]
    for extra in extra_references:
        references.append(_finite_joints(extra, "Extra IK reference"))
    target = np.array(pose_m, dtype=float, copy=True)
    target[:3, 3] *= 1000.0
    row = target.reshape(-1).tolist()
    found = []
    first = None
    for index, ref in enumerate(references):
        solved = _call_ik(kine, ik_type, row, ref)
        if index == 0:
            first = solved
        chosen = _accepted_joints(solved, kine, pose_m)
        if index == 0 and chosen is not None:
            return chosen
        if chosen is not None:
            found.append(chosen)
            continue
        if not solved:
            continue
        for seed in _seeds_inside_limits(solved, ref):
            candidate = _accepted_joints(_call_ik(kine, ik_type, row, seed), kine, pose_m)
            if candidate is not None:
                found.append(candidate)
    if not found:
        rejected = first.get_output_ret_joint() if first else None
        position = np.round(np.asarray(pose_m, dtype=float)[:3, 3] * 1000.0, 1).tolist()
        raise RuntimeError(f"抓取法兰到不了，逆解超限、奇异或不可达。目标 mm {position}，被拒绝的关节 {rejected}")
    chosen = min(found, key=lambda joints: float(np.linalg.norm(np.asarray(joints) - np.asarray(reference))))
    print("当前关节附近的逆解超出限位，已改用限位内的另一组解。", flush=True)
    return chosen


def retreat_distances(requested_m):
    """Requested backup first, then 10 mm steps down to 20 mm."""
    if not np.isfinite(requested_m) or not 0 < float(requested_m) <= 0.2:
        raise ValueError("Retreat distance must be within (0, 0.2] m")
    distances = []
    value = float(requested_m)
    while value >= min(float(requested_m), 0.02) - 1e-9:
        distances.append(round(value, 4))
        value -= 0.01
        if value < 0.02 - 1e-9:
            break
    return distances


def tag_flange_from_camera(flange_cam, cam_tag):
    """Flange pose in the tag frame. The arm base cancels for a rigid hand-eye."""
    return np.linalg.inv(np.asarray(cam_tag, dtype=float)) @ np.linalg.inv(np.asarray(flange_cam, dtype=float))


def quat_xyzw(rotation):
    r = np.asarray(rotation, dtype=float)
    trace = float(np.trace(r))
    if trace > 0.0:
        scale = np.sqrt(trace + 1.0) * 2.0
        quat = np.array([
            (r[2, 1] - r[1, 2]) / scale,
            (r[0, 2] - r[2, 0]) / scale,
            (r[1, 0] - r[0, 1]) / scale,
            0.25 * scale,
        ])
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        scale = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        quat = np.array([
            0.25 * scale,
            (r[0, 1] + r[1, 0]) / scale,
            (r[0, 2] + r[2, 0]) / scale,
            (r[2, 1] - r[1, 2]) / scale,
        ])
    elif r[1, 1] > r[2, 2]:
        scale = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        quat = np.array([
            (r[0, 1] + r[1, 0]) / scale,
            0.25 * scale,
            (r[1, 2] + r[2, 1]) / scale,
            (r[0, 2] - r[2, 0]) / scale,
        ])
    else:
        scale = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        quat = np.array([
            (r[0, 2] + r[2, 0]) / scale,
            (r[1, 2] + r[2, 1]) / scale,
            0.25 * scale,
            (r[1, 0] - r[0, 1]) / scale,
        ])
    quat /= np.linalg.norm(quat)
    return quat


def rotation_error_deg(left, right):
    cosine = np.clip((np.trace(np.asarray(left)[:3, :3].T @ np.asarray(right)[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.rad2deg(np.arccos(cosine)))


def poses_agree(poses, translation_mm=20., rotation_deg=15.):
    """True when every sample places the hand on the tag the same way."""
    if len(poses) <= 1:
        return True
    origin = np.asarray(poses[0], dtype=float)
    for pose in poses[1:]:
        pose = np.asarray(pose, dtype=float)
        if np.linalg.norm(pose[:3, 3] - origin[:3, 3]) * 1000.0 > translation_mm:
            return False
        if rotation_error_deg(origin, pose) > rotation_deg:
            return False
    return True


def consistent_samples(samples, translation_mm=20., rotation_deg=15.):
    """Keep the largest group that puts the hand on the tag the same way.

    One older demonstration can disagree with the later ones. Planning with
    that pose puts the hand beside the drill even though the other samples agree.
    """
    if len(samples) <= 1:
        return samples
    groups = []
    for seed in samples:
        group = [other for other in samples
                 if poses_agree([seed["T_tag_flange"], other["T_tag_flange"]],
                                translation_mm, rotation_deg)]
        groups.append(frozenset(id(item) for item in group))
    best_size = max(len(group) for group in groups)
    if best_size < 2:
        return samples
    distinct = {group for group in groups if len(group) == best_size}
    if len(distinct) != 1:
        return samples
    chosen = distinct.pop()
    return [item for item in samples if id(item) in chosen]


def average_pose(poses):
    translations = np.mean([np.asarray(pose, dtype=float)[:3, 3] for pose in poses], axis=0)
    quaternions = []
    for pose in poses:
        quat = quat_xyzw(np.asarray(pose, dtype=float)[:3, :3])
        if quaternions and float(np.dot(quat, quaternions[0])) < 0.0:
            quat = -quat
        quaternions.append(quat)
    quat = np.mean(quaternions, axis=0)
    quat /= np.linalg.norm(quat)
    return pose_from_xyz_quat(translations, quat)


def right_arm_mask():
    """Command the right arm only. The left arm keeps the position it already has."""
    return np.array([False] * 7 + [True] * 7)


def left_arm_mask():
    """Command the left arm only. The right arm keeps the grasp it already has."""
    return np.array([True] * 7 + [False] * 7)


def view_time_scale(index):
    """The first three observation points run in half the usual time."""
    if index < 1:
        raise ValueError("Observation index starts at 1")
    return 0.5 if index <= 3 else 1.0


def load_approach_joints(taught):
    """Recorded right-arm approach, or None when the operator has not stored one."""
    raw = taught.get("approach_joints_deg")
    if not raw:
        return None
    rows = [_finite_joints(item, "Approach joints") for item in raw]
    if len(rows) < 2:
        return None
    return rows


def load_view_joints(taught):
    """Right-arm waypoints that bring the drill into the wrist camera."""
    raw = taught.get("view_joints_deg")
    if not raw:
        raise ValueError("Teaching file needs view_joints_deg")
    return [_finite_joints(item, "View joints") for item in raw]


def load_hole_joints(taught):
    """Nine right-arm waypoints from the drill grasp toward the screw plate."""
    raw = taught.get("hole_joints_deg")
    if not raw:
        raise ValueError("Teaching file needs hole_joints_deg")
    rows = [_finite_joints(item, "Hole joints") for item in raw]
    if len(rows) != 9:
        raise ValueError("Hole approach needs 9 joint waypoints")
    return rows


def load_lower_hole_joints(taught):
    """Five right-arm waypoints from the upper hole onto the lower hole."""
    raw = taught.get("lower_hole_joints_deg")
    if not raw:
        raise ValueError("Teaching file needs lower_hole_joints_deg")
    rows = [_finite_joints(item, "Lower hole joints") for item in raw]
    if len(rows) != 5:
        raise ValueError("Lower hole approach needs 5 joint waypoints")
    return rows


def load_lower_insert_joints(taught):
    """Right-arm pose with the drill tip in the lower hole."""
    raw = taught.get("lower_insert_joints_deg")
    if raw is None:
        raise ValueError("Teaching file needs lower_insert_joints_deg")
    return _finite_joints(raw, "Lower insert joints")


def load_drill_return_joints(taught):
    """Right-arm waypoints that leave the tile after the lower screw. The hand opens at point 9."""
    raw = taught.get("drill_return_joints_deg")
    if not raw:
        raise ValueError("Teaching file needs drill_return_joints_deg")
    rows = [_finite_joints(item, "Drill return joints") for item in raw]
    if len(rows) != 15:
        raise ValueError("Drill return needs 15 joint waypoints")
    return rows


def load_tray_return_joints(taught):
    """Left-arm waypoints that put the tray back. The gripper opens at point 8."""
    raw = taught.get("tray_return_joints_deg")
    if not raw:
        raise ValueError("Teaching file needs tray_return_joints_deg")
    rows = [_finite_joints(item, "Tray return joints") for item in raw]
    if len(rows) != 13:
        raise ValueError("Tray return needs 13 joint waypoints")
    return rows


def holes_named(holes, name):
    """Keep the holes recorded under one name, such as upper or lower."""
    name = str(name)
    return [hole for hole in holes if str(hole.get("name", "")) == name]


def paired_hole(holes, source_id, name):
    """The other hole on the same tile, for example T2_upper to T2_lower."""
    prefix = str(source_id).rsplit("_", 1)[0]
    for hole in holes_named(holes, name):
        if str(hole["id"]).rsplit("_", 1)[0] == prefix:
            return hole
    return None


def tip_in_flange(flange, hole_point):
    """Drill-tip position in the flange frame when that tip is on hole_point."""
    point = np.asarray(hole_point, dtype=float)
    flange = np.asarray(flange, dtype=float)
    return flange[:3, :3].T @ (point - flange[:3, 3])


def flange_on_tip(flange, tip, target_point):
    """Same flange orientation, translated so the calibrated tip meets target_point."""
    goal = np.array(flange, copy=True)
    goal[:3, 3] = np.asarray(target_point, dtype=float) - flange[:3, :3] @ np.asarray(tip, dtype=float)
    return goal


def solve_tip_seat(kine, ik_type, seat_joints, source_point, target_point, seed_joints, limit_deg=40.):
    """Move the confirmed tip onto another hole without changing the seated orientation."""
    flange = flange_from_joints(kine, seat_joints)
    tip = tip_in_flange(flange, source_point)
    goal = flange_on_tip(flange, tip, target_point)
    solved = _solve_step(kine, ik_type, goal, seed_joints, limit_deg, 0.)
    return solved, tip


def load_insert_joints(taught):
    """Taught poses with the drill tip already in the screw hole.

    One pose or a list of poses. Later poses are the newer alternatives.
    """
    raw = taught.get("insert_joints_deg")
    if raw is None:
        raise ValueError("Teaching file needs insert_joints_deg")
    rows = raw if raw and isinstance(raw[0], (list, tuple)) else [raw]
    parsed = [_finite_joints(item, "Insert joints") for item in rows]
    if not parsed:
        raise ValueError("Need at least one insertion pose")
    return parsed


def holes_from_fixed_camera(base_cam, camera_holes):
    """Move hole poses from a fixed camera into the arm base."""
    base_cam = np.asarray(base_cam, dtype=float)
    poses = []
    for hole in camera_holes:
        pose = {
            "id": hole["id"],
            "name": hole.get("name", ""),
            "pose": base_cam @ np.asarray(hole["pose"], dtype=float),
        }
        if hole.get("tile") is not None:
            pose["tile"] = hole["tile"]
        poses.append(pose)
    return poses


def _lateral_distance(left, right, axis):
    delta = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
    return float(np.linalg.norm(delta - float(np.dot(delta, axis)) * axis))


def label_tiles_from_head(tiles, head_holes, camera_axis, max_lateral_m=0.02):
    """Give each wrist tile the head camera's upper and lower names.

    The wrist positions stay. Matching ignores the wrist camera's depth, which
    is not used to seat the bit either. A tile is dropped when its two holes do
    not land on two different head holes inside the lateral limit.
    """
    axis = np.asarray(camera_axis, dtype=float)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-8:
        raise ValueError("Camera axis is degenerate")
    axis = axis / norm
    if not np.isfinite(max_lateral_m) or not 0 < max_lateral_m <= 0.05:
        raise ValueError("Head match radius must be within (0, 50] mm")
    labeled = []
    notes = []
    for tile in tiles:
        assigned = {}
        used = set()
        failed = None
        for role in ("upper", "lower"):
            point = np.asarray(tile[role]["pose"], dtype=float)[:3, 3]
            choices = []
            for index, head in enumerate(head_holes):
                if index in used:
                    continue
                head_point = np.asarray(head["pose"], dtype=float)[:3, 3]
                choices.append((_lateral_distance(point, head_point, axis), index, head))
            if not choices:
                failed = f"瓦片{tile['tile']}的{role}没有头部孔可对应"
                break
            distance, index, head = min(choices)
            name = str(head.get("name", ""))
            if distance > max_lateral_m:
                failed = (f"瓦片{tile['tile']}的{role}离最近头部孔 {distance * 1000:.1f} mm，"
                          f"超过 {max_lateral_m * 1000:.0f} mm")
                break
            if name not in ("upper", "lower") or name in assigned:
                failed = f"瓦片{tile['tile']}对到的头部名称不是一上一下"
                break
            used.add(index)
            item = dict(tile[role])
            item["name"] = name
            item["head_id"] = str(head.get("id", ""))
            item["head_lateral_m"] = distance
            assigned[name] = item
        if failed is not None:
            notes.append(failed)
            continue
        labeled.append({"tile": tile["tile"], "upper": assigned["upper"], "lower": assigned["lower"]})
        for name in ("upper", "lower"):
            item = assigned[name]
            notes.append(
                f"头部把腕部孔认成{name}（{item['head_id']}），侧向 {item['head_lateral_m'] * 1000:.1f} mm")
    return labeled, notes


def holes_in_base(flange, flange_cam, camera_holes):
    """Move hole poses from the wrist camera into the arm base."""
    flange = np.asarray(flange, dtype=float)
    flange_cam = np.asarray(flange_cam, dtype=float)
    found = []
    for hole in camera_holes:
        pose = {
            "id": hole["id"],
            "name": hole.get("name", ""),
            "pose": flange @ flange_cam @ np.asarray(hole["pose"], dtype=float),
        }
        if hole.get("tile") is not None:
            pose["tile"] = hole["tile"]
        if hole.get("pixel_xy") is not None:
            pose["pixel_xy"] = [float(v) for v in hole["pixel_xy"]]
        found.append(pose)
    return found


def remember_fixed_holes(taught, joints_deg, holes_base, utc):
    """Store screw holes in the arm base. The tile does not move after this."""
    joints = [round(float(v), 3) for v in joints_deg]
    if len(joints) != 7 or not np.isfinite(joints).all():
        raise ValueError("Fixed-hole joints must be 7 finite degrees")
    if not holes_base:
        raise ValueError("Need at least one screw hole")
    taught["fixed_holes"] = {
        "utc": utc,
        "joints_deg": joints,
        "holes": [{
            "id": str(hole["id"]),
            "name": str(hole.get("name", "")),
            "pose": np.round(np.asarray(hole["pose"], dtype=float), 6).tolist(),
        } for hole in holes_base],
    }
    return taught


def load_fixed_holes(taught):
    """Stored base-frame screw holes, or None when the tile has not been recorded.

    target_ids keeps the holes of one tile. The result image numbers only the
    tiles that got a pose, so its T1 can be a later id in this list.
    """
    raw = taught.get("fixed_holes") or {}
    holes = raw.get("holes") or []
    if not holes:
        return None
    loaded = [{
        "id": str(item.get("id", "")),
        "name": str(item.get("name", "")),
        "pose": load_matrix(item["pose"]),
    } for item in holes]
    wanted = raw.get("target_ids")
    if not wanted:
        return loaded
    chosen = {str(item) for item in wanted}
    loaded = [item for item in loaded if item["id"] in chosen]
    if not loaded:
        raise ValueError("Fixed-hole target_ids matched no stored hole")
    return loaded


# A neighbour tile is about 100 mm away. Reject a detection farther than this
# from the taught bit so the arm does not seat on the wrong tile.
TILE_MATCH_M = 0.08


def load_drill_tip(taught):
    """Drill bit position in the flange, metres, from the seated teaching."""
    raw = taught.get("drill_tip_in_flange_m")
    if raw is None:
        raise ValueError("Teaching file needs drill_tip_in_flange_m")
    tip = np.asarray(raw, dtype=float)
    if tip.shape != (3,) or not np.isfinite(tip).all():
        raise ValueError("Drill tip must be 3 finite metres in the flange frame")
    return tip


def tip_of_length(tip, length_m=None):
    """Same flange direction as tip, with the measured bit length."""
    if length_m is None:
        length_m = DRILL_LENGTH_M
    return _unit(tip) * float(length_m)


def tip_point_at(kine, joints_deg, tip):
    """Drill bit position in the same frame as flange_from_joints."""
    flange = flange_from_joints(kine, joints_deg)
    return flange[:3, 3] + flange[:3, :3] @ np.asarray(tip, dtype=float)


def tiles_from_holes(holes):
    """Tiles that have both an upper and a lower hole.

    The vision node groups a tile with items[].tile. That number is not stable
    across frames, so callers match geometry rather than a stored id.
    """
    groups = {}
    order = []
    for hole in holes:
        key = hole.get("tile")
        if key is None or key == "":
            key = str(hole.get("id", "")).rsplit("_", 1)[0]
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(hole)
    tiles = []
    for key in order:
        items = groups[key]
        upper = next((item for item in items if item.get("name") == "upper"), None)
        lower = next((item for item in items if item.get("name") == "lower"), None)
        if upper is None or lower is None:
            continue
        tiles.append({"tile": key, "upper": upper, "lower": lower})
    return tiles


# Head D435i is configured at 1280x720. The tile to unscrew is the paired
# tile nearest this image center, not the one nearest the drill.
HEAD_IMAGE_CENTER = (640.0, 360.0)


def middle_tile(holes, image_center=HEAD_IMAGE_CENTER):
    """Return the paired tile closest to the middle of the head image, and its pixel center.

    Tile numbers change between frames. The head camera frames the board, so
    the middle tile is the one whose two holes sit nearest the image center.
    """
    center = np.asarray(image_center, dtype=float)
    if center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError("Image center must be two finite pixels")
    ranked = []
    for tile in tiles_from_holes(holes):
        pixels = []
        for role in ("upper", "lower"):
            raw = tile[role].get("pixel_xy")
            if raw is None:
                pixels = None
                break
            point = np.asarray(raw, dtype=float)
            if point.shape != (2,) or not np.isfinite(point).all():
                raise ValueError("pixel_xy must be two finite pixels")
            pixels.append(point)
        if not pixels:
            continue
        pixel = np.mean(pixels, axis=0)
        ranked.append((float(np.linalg.norm(pixel - center)), pixel, tile))
    if not ranked:
        raise ValueError("头部结果没有带像素坐标的成对瓦片，不能判断中间瓦片")
    _distance, pixel, tile = min(ranked, key=lambda item: item[0])
    return tile, pixel


def drop_camera_depth_bias(tile, taught_tip, camera_axis):
    """Remove the upper hole's camera-depth offset from both holes.

    The image box can be right while the depth at the image edge is not.
    The sideways offset and the spacing between the two holes stay.
    """
    axis = np.asarray(camera_axis, dtype=float)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-8:
        raise ValueError("Camera axis is degenerate")
    axis = axis / norm
    taught_tip = np.asarray(taught_tip, dtype=float)
    upper = np.asarray(tile["upper"]["pose"], dtype=float)[:3, 3]
    along = float(np.dot(upper - taught_tip, axis))
    corrected = {"tile": tile["tile"]}
    for name in ("upper", "lower"):
        pose = np.array(tile[name]["pose"], copy=True)
        pose[:3, 3] = pose[:3, 3] - along * axis
        item = dict(tile[name])
        item["pose"] = pose
        corrected[name] = item
    return corrected, along


def number_tiles(holes):
    """Number paired tiles from top to bottom, then left to right.

    The vision tile id changes between frames. The number on the result image
    is the one the operator types.
    """
    ranked = []
    for index, tile in enumerate(tiles_from_holes(holes)):
        pixels = []
        for role in ("upper", "lower"):
            raw = tile[role].get("pixel_xy")
            if raw is None:
                continue
            point = np.asarray(raw, dtype=float)
            if point.shape != (2,) or not np.isfinite(point).all():
                raise ValueError("pixel_xy must be two finite pixels")
            pixels.append(point)
        center = np.mean(pixels, axis=0) if pixels else None
        ranked.append((index, tile, center))
    # One tile is about 80 px tall. Tiles whose centers are within 50 px
    # share a row, then that row is numbered left to right.
    rows = []
    for _index, tile, center in sorted(ranked, key=lambda item: 1e9 if item[2] is None else float(item[2][1])):
        if center is None or not rows or abs(float(center[1]) - rows[-1][0]) > 50.:
            anchor = 1e9 if center is None else float(center[1])
            rows.append([anchor, []])
        rows[-1][1].append((tile, center))
    numbered = []
    choice = 1
    for _anchor, row in rows:
        for tile, center in sorted(row, key=lambda item: 1e9 if item[1] is None else float(item[1][0])):
            item = dict(tile)
            item["choice"] = choice
            item["pixel_center"] = None if center is None else center
            numbered.append(item)
            choice += 1
    if not numbered:
        raise ValueError("没有成对的瓦片可以编号")
    return numbered


def hole_pose_delta(reference, other, axis):
    """Position and orientation difference of two hole poses in the same frame.

    Depth is the component along axis. Lateral is the remainder. Rotation is
    the angle between the two hole frames.
    """
    reference = np.asarray(reference, dtype=float)
    other = np.asarray(other, dtype=float)
    if reference.shape != (4, 4) or other.shape != (4, 4):
        raise ValueError("Hole poses must be 4x4")
    direction = _unit(axis)
    delta = other[:3, 3] - reference[:3, 3]
    depth = float(np.dot(delta, direction))
    lateral = float(np.linalg.norm(delta - depth * direction))
    relative = reference[:3, :3].T @ other[:3, :3]
    cosine = float(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0))
    return {
        "position_mm": float(np.linalg.norm(delta) * 1000.0),
        "lateral_mm": lateral * 1000.0,
        "depth_mm": depth * 1000.0,
        "rotation_deg": float(np.rad2deg(np.arccos(cosine))),
    }


def closest_tile(tiles, upper_pose, lower_pose):
    """Wrist tile whose two holes sit nearest this head tile."""
    if not tiles:
        return None
    target = 0.5 * (np.asarray(upper_pose, dtype=float)[:3, 3] + np.asarray(lower_pose, dtype=float)[:3, 3])

    def midpoint(tile):
        return 0.5 * (np.asarray(tile["upper"]["pose"], dtype=float)[:3, 3]
                      + np.asarray(tile["lower"]["pose"], dtype=float)[:3, 3])

    return min(tiles, key=lambda tile: float(np.linalg.norm(midpoint(tile) - target)))


def tile_with_choice(numbered, choice=TAUGHT_CHOICE):
    """The paired tile drawn with this yellow number. Detector ids are ignored."""
    found = [tile for tile in numbered if int(tile.get("choice", -1)) == int(choice)]
    if len(found) != 1:
        return None
    return found[0]


def tile_with_id(holes, tile_id):
    """The paired tile whose detector id is tile_id. Ids are only for this frame."""
    found = []
    prefix = f"T{int(tile_id)}_"
    for tile in tiles_from_holes(holes):
        key = tile.get("tile")
        names = [str(tile[role].get("id", "")) for role in ("upper", "lower")]
        if key == tile_id or str(key) == str(tile_id) or any(name.startswith(prefix) for name in names):
            found.append(tile)
    if len(found) != 1:
        return None
    return found[0]


def host_result_image(raw):
    """Map the container result path onto the directory mounted on this PC."""
    if not raw:
        return None
    path = Path(str(raw))
    mounted = RESULT_IMAGE_DIR / path.name
    if mounted.is_file():
        return mounted
    if path.is_file():
        return path
    return None


def draw_tile_numbers(source, tiles, destination=CHOICE_IMAGE):
    """Write a copy of the result image with the choice numbers on the color view."""
    import cv2
    image = cv2.imread(str(source)) if source is not None else None
    if image is None:
        return None
    for tile in tiles:
        center = tile.get("pixel_center")
        if center is None:
            continue
        u, v = int(round(float(center[0]))), int(round(float(center[1])))
        if not (0 <= u < image.shape[1] and 0 <= v < image.shape[0]):
            continue
        origin = (u - 18, v + 12)
        label = str(int(tile["choice"]))
        cv2.circle(image, (u, v), 32, (0, 0, 0), -1)
        cv2.circle(image, (u, v), 28, (0, 255, 255), -1)
        cv2.putText(image, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 4, cv2.LINE_AA)
    if not cv2.imwrite(str(destination), image):
        raise RuntimeError(f"写不了瓦片序号图 {destination}")
    return Path(destination)


def show_choice_image(path):
    if path is None or not os.environ.get("DISPLAY"):
        return
    try:
        subprocess.Popen(["xdg-open", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        return


def traj_code(state):
    """Planner state byte: 0 idle, 1 receiving, 2 received, 3 or more running."""
    if isinstance(state, (bytes, bytearray)):
        return int(state[0]) if state else 0
    if isinstance(state, str):
        return ord(state) if state else 0
    return int(state)


def flange_xyzabc(kine, flange_m):
    """SDK XYZABC: millimetres and degrees. The flange matrix is in metres."""
    mat = np.array(flange_m, dtype=float)
    if mat.shape != (4, 4) or not np.isfinite(mat).all():
        raise ValueError("Flange pose must be a finite 4x4")
    mat[:3, 3] *= 1000.0
    pose = kine.mat4x4_to_xyzabc(mat.tolist())
    if not pose or len(pose) != 6 or not np.isfinite(pose).all():
        raise RuntimeError("法兰位姿不能转成 XYZABC")
    return [float(v) for v in pose]


def joints_within_j6(points, ceiling):
    """movLA points are joint degrees. Refuse a line that would pass 58° on joint 6."""
    limit = float(ceiling) + 0.05
    for row in points:
        if len(row) != 7 or not np.isfinite(row).all():
            return False
        if abs(float(row[5])) > limit:
            return False
    return True


def nearest_upper_tile(tiles, tip_point):
    """Return the tile whose upper hole is closest to the taught drill bit, and that distance."""
    if not tiles:
        raise ValueError("Need a detected tile")
    tip_point = np.asarray(tip_point, dtype=float)
    def distance(tile):
        point = np.asarray(tile["upper"]["pose"], dtype=float)[:3, 3]
        return float(np.linalg.norm(point - tip_point))
    chosen = min(tiles, key=distance)
    return chosen, distance(chosen)


def seat_tip(kine, ik_type, seat_joints, tip, target_point, limit_deg=40.):
    """Keep the taught seat orientation and put the drill bit on target_point."""
    flange = flange_from_joints(kine, seat_joints)
    goal = flange_on_tip(flange, tip, target_point)
    solved = _solve_step(kine, ik_type, goal, seat_joints, limit_deg, 0.)
    if solved is None:
        return None
    return np.asarray(solved, dtype=float)


def plan_tile_seats(kine, ik_type, upper_joints, lower_rows, lower_joints, tip, tile, limit_deg=40.):
    """Seat the taught bit on this tile's upper hole, then on its lower hole.

    The five lower waypoints keep the joint change of the upper correction, so
    the approach stays attached to the corrected upper pose.
    """
    upper_point = np.asarray(tile["upper"]["pose"], dtype=float)[:3, 3]
    lower_point = np.asarray(tile["lower"]["pose"], dtype=float)[:3, 3]
    upper_seat = seat_tip(kine, ik_type, upper_joints, tip, upper_point, limit_deg)
    if upper_seat is None:
        return None
    delta = upper_seat - np.asarray(upper_joints, dtype=float)
    shifted = []
    for row in list(lower_rows) + [lower_joints]:
        joints = np.asarray(row, dtype=float) + delta
        if _limit_margin(joints) < 0.:
            return None
        shifted.append(joints)
    lower_seat = seat_tip(kine, ik_type, shifted[-1], tip, lower_point, limit_deg)
    if lower_seat is None:
        return None
    return upper_seat, shifted[:-1], lower_seat


def choose_insertion(kine, insert_rows, tag_flange, holes_base):
    """Pick the insertion whose drill axis passes closest to a perceived hole.

    Returns the zero-based index, the joint row, and the aim result or None.
    A newer pose wins when the misses are equal.
    """
    if not insert_rows:
        raise ValueError("Need at least one insertion pose")
    ranked = []
    for index, joints in enumerate(insert_rows):
        aimed = aim_insertion(flange_from_joints(kine, joints), tag_flange, holes_base)
        perp = np.inf if aimed is None else float(aimed["perp_m"])
        ranked.append((perp, -index, index, joints, aimed))
    _perp, _newer, index, joints, aimed = min(ranked)
    return index, joints, aimed


def shift_along_red(pose, distance_m=None):
    """Move a hole along pose +X, the red arrow drawn on the result image."""
    if distance_m is None:
        distance_m = HOLE_RED_SHIFT_M
    shifted = np.array(pose, dtype=float, copy=True)
    shifted[:3, 3] = shifted[:3, 3] + float(distance_m) * shifted[:3, 0]
    return shifted


def shift_along_green(pose, distance_m=None):
    """Move a hole along pose +Y. Negative distance is opposite the green arrow."""
    if distance_m is None:
        distance_m = HOLE_GREEN_SHIFT_M
    shifted = np.array(pose, dtype=float, copy=True)
    shifted[:3, 3] = shifted[:3, 3] + float(distance_m) * shifted[:3, 1]
    return shifted


def hole_poses_from_result(payload):
    """Camera poses of the screw holes in one successful holes result."""
    if not payload.get("ok") or payload.get("mode") != "holes":
        raise RuntimeError(f"Perception is not a successful holes detection: {payload.get('error')}")
    found = []
    for item in payload.get("items", []):
        if not item.get("ok"):
            continue
        pose = pose_from_xyz_quat(item["xyz_m"], item["quat_xyzw"])
        name = str(item.get("name", ""))
        if name in ("upper", "lower"):
            pose = shift_along_green(shift_along_red(pose))
        if name == "upper":
            pose = shift_along_red(pose, HOLE_UPPER_RED_EXTRA_M)
        if name == "lower":
            pose = shift_along_red(pose, HOLE_LOWER_RED_EXTRA_M)
        entry = {
            "id": str(item.get("id", "")),
            "tile": None if item.get("tile") is None else int(item["tile"]),
            "name": str(item.get("name", "")),
            "pose": pose,
        }
        if item.get("pixel_xy") is not None:
            entry["pixel_xy"] = [float(v) for v in item["pixel_xy"]]
        found.append(entry)
    if not found:
        raise RuntimeError("螺孔检测没有可用的孔")
    return found


def drill_ray(flange_insert, tag_flange):
    """Origin and unit direction of the drill, in the same frame as flange_insert.

    The forward screwdriver tag's +Y axis points from the tag toward the chuck.
    """
    tag = np.asarray(flange_insert, dtype=float) @ np.linalg.inv(np.asarray(tag_flange, dtype=float))
    direction = np.asarray(tag[:3, 1], dtype=float)
    norm = float(np.linalg.norm(direction))
    if norm < 1e-8:
        raise ValueError("Drill axis is degenerate")
    return tag[:3, 3], direction / norm


def aim_insertion(flange_insert, tag_flange, holes_base):
    """Return the hole nearest the drill axis and the flange shifted onto that hole.

    holes_base entries are dicts with id and a 4x4 pose. The shift is the
    perpendicular miss from the axis to the hole, so the taught depth stays.
    """
    origin, direction = drill_ray(flange_insert, tag_flange)
    best = None
    for hole in holes_base:
        point = np.asarray(hole["pose"], dtype=float)[:3, 3]
        along = float(np.dot(point - origin, direction))
        if not 0.02 <= along <= 0.25:
            continue
        closest = origin + direction * along
        perp = float(np.linalg.norm(point - closest))
        if best is None or perp < best[0]:
            best = (perp, point - closest, hole["id"])
    if best is None:
        return None
    perp, shift, hole_id = best
    goal = np.array(flange_insert, copy=True)
    goal[:3, 3] = np.asarray(flange_insert, dtype=float)[:3, 3] + shift
    return {"id": hole_id, "perp_m": perp, "goal": goal}


# Eighteen right-arm samples. Point 6 is the wrist look. Point 8 is the look
# pose in front of the tile. The seated poses below are commanded directly.
# The point-6 image lateral is not used. The left arm stays at LEFT_HOLD_DEG.
LEFT_HOLD_DEG = np.array(
    [110.781, -72.962, -87.916, -13.224, -6.778, 16.730, 6.469], dtype=float)
# Left arm picks up the tray after the right arm reaches approach point 3.
# The gripper closes at carry point 6 and stays closed. The arm waits at the
# last carry point. The drill does not spin at return point 1. The right arm
# keeps moving, and the left arm stays still for 10 s from that arrival.
# The gripper opens at return point 9 and stays open after a 1 s pause.
LEFT_SPEED_RATIO = 15
LEFT_SPEED_DEG_S = 15.0
LEFT_CLOSE_AT = 6
LEFT_OPEN_AT = 9
LEFT_OPEN_PAUSE_SEC = 1.0
LEFT_RETRACT_DELAY_SEC = 10.0
RETURN_SPIN_SEC = 2.0
LEFT_CARRY_DEG = np.array([
    [110.781, -72.962, -87.916, -13.224, -6.778, 16.730, 6.469],
    [143.653, -53.839, -97.299, -62.635, -16.427, 26.362, -17.085],
    [147.917, -40.912, -100.242, -100.051, -41.188, 54.739, -15.803],
    [125.207, -49.263, -71.126, -94.242, -65.399, 58.340, 32.043],
    [107.318, -36.651, -39.215, -86.100, -87.972, 38.374, 33.494],
    [98.637, -50.594, -29.845, -58.518, -74.265, 35.835, 17.506],
    [100.656, -36.710, -28.786, -76.858, -84.257, 33.165, 17.784],
    [100.283, -37.986, -31.262, -73.256, -83.890, 38.455, 15.856],
    [92.185, -27.617, -36.129, -81.493, -92.938, 51.497, 14.188],
    [36.573, -44.684, 1.283, -78.414, -139.716, 53.496, 41.822],
    [-1.362, -68.156, 36.477, -57.693, -171.500, 57.622, 36.545],
    [-13.713, -70.793, 42.441, -55.459, -171.500, 58.500, 35.422],
], dtype=float)
LEFT_RETURN_DEG = np.array([
    [-23.628, -53.617, 55.001, -82.111, -171.500, 57.472, 36.737],
    [18.731, -68.485, 57.466, -68.322, -154.599, 39.465, 33.110],
    [17.342, -71.021, 54.803, -93.933, -123.438, -2.070, 49.685],
    [23.335, -87.716, 71.066, -95.996, -94.967, -22.971, 74.183],
    [62.775, -61.063, 32.007, -54.323, -54.079, -58.500, 35.422],
    [34.986, -47.654, 49.321, -99.636, -138.922, -18.318, 31.763],
    [28.397, -43.706, 61.459, -95.244, -137.357, 3.604, 27.699],
    [39.969, -44.703, 63.520, -85.669, -133.255, 4.533, 12.967],
    [50.322, -53.302, 60.964, -68.175, -136.356, 8.038, 4.907],
    [39.897, -44.485, 66.025, -85.474, -131.844, 0.425, 8.246],
    [35.339, -26.423, 75.855, -70.703, -123.404, 1.532, -15.790],
], dtype=float)
# After the tray is back at LEFT_RETURN_DEG[-1], the left arm goes only to
# install point 1. Later install points, and the right-arm install path, are
# removed. Gripper entries are (clockwise degrees, opening). Opening 1000 is
# open and 0 is closed. None keeps the previous gripper command.
LEFT_INSTALL_RIGHT_INDEX = 7
LEFT_INSTALL_DEG = np.array([
    [19.589, -42.595, 82.963, -86.761, -137.043, 1.591, -4.084],
], dtype=float)
LEFT_INSTALL_GRIP = [
    (914, 1000),
]
RIGHT_INSTALL_DEG = np.zeros((0, 7), dtype=float)
COARSE_RIGHT_DEG = np.array([
    [-113.187, -74.624, 71.681, -8.469, -3.829, -2.269, 4.000],
    [-152.357, -64.078, 77.211, -49.268, -4.987, -39.038, -16.927],
    [-171.191, -40.877, 85.500, -95.957, 2.171, -54.947, -25.031],
    [-126.658, -44.005, 75.294, -111.236, 29.385, -27.032, -16.448],
    [-95.972, -53.213, 64.348, -115.948, 37.315, -9.431, -1.678],
    [-82.002, -76.083, 55.805, -109.390, 23.679, 1.075, -19.129],
    [-64.812, -89.310, 54.706, -105.928, 21.671, 26.186, -33.276],
    [-42.599, -69.940, 42.101, -107.167, 25.813, 56.022, -26.444],
    [-40.550, -87.041, 47.913, -92.446, 31.471, 57.993, -34.637],
    [-47.685, -102.266, 62.664, -89.741, 20.950, 57.757, -34.816],
    [-51.102, -102.445, 62.471, -95.213, 17.106, 58.542, -31.759],
    [-56.893, -103.589, 60.863, -93.790, 5.366, 56.511, -28.560],
    [-53.130, -99.161, 58.821, -91.412, 18.917, 54.655, -33.379],
    [-53.136, -101.622, 58.081, -88.109, 4.285, 58.544, -26.170],
    [-71.443, -86.331, 51.334, -111.121, -2.652, 42.596, -20.949],
    [-32.526, -60.937, 42.288, -90.766, 68.553, 57.578, 0.788],
    [-26.539, -59.160, 35.005, -88.810, 67.257, 58.500, 5.027],
    [-147.351, -49.590, 85.661, -118.849, 10.266, -12.746, -12.762],
    [-121.229, -64.448, 82.282, -31.368, 8.873, -20.480, 21.125],
    [-113.187, -74.624, 71.681, -8.469, -3.829, -2.270, 4.000],
], dtype=float)
# Facing the screw, 10 mm short along the drill, then fully seated.
# These replace the image lateral, which walks off the tile toward -X.
UPPER_STANDOFF_DEG = np.array(
    [-46.786, -100.421, 59.240, -89.019, 18.342, 58.302, -35.195], dtype=float)
UPPER_SEATED_DEG = np.array(
    [-45.311, -101.820, 59.355, -84.299, 17.422, 56.809, -35.521], dtype=float)
LOWER_STANDOFF_DEG = np.array(
    [-52.696, -98.447, 55.543, -91.302, 15.660, 58.469, -35.292], dtype=float)
LOWER_SEATED_DEG = np.array(
    [-51.642, -98.678, 56.235, -87.342, 16.178, 57.105, -33.657], dtype=float)
# After the upper hole returns to its facing joints, visit these two poses.
# The drill spins at the second one, in the same direction used to unscrew.
UPPER_RETREAT_DEG = np.array([
    [-50.580, -88.610, 49.001, -102.153, 18.852, 58.188, -35.056],
    [-26.617, -61.343, 43.322, -97.410, 96.913, 54.084, -36.067],
], dtype=float)
UPPER_RETREAT_SPIN_SEC = 2.0
# The last numbered tile keeps the first 8 approach points, then uses these
# facing and retreat joints. Insertion still follows the perceived hole.
LAST_UPPER_FACE_DEG = np.array(
    [-50.793, -96.858, 67.851, -96.069, 26.209, 57.476, -36.215], dtype=float)
LAST_UPPER_RETREAT_DEG = np.array([
    [-53.769, -93.833, 64.251, -98.366, 3.292, 56.513, -18.907],
    [-51.922, -71.170, 59.062, -109.945, 16.368, 57.298, -3.616],
    [-27.968, -54.842, 44.800, -95.701, 36.039, 58.500, 24.398],
], dtype=float)
LAST_LOWER_FACE_DEG = np.array(
    [-56.854, -90.147, 61.372, -98.743, 9.479, 57.968, -22.217], dtype=float)
LAST_LOWER_RETREAT_DEG = np.array(
    [-53.131, -81.121, 51.398, -99.310, 5.064, 58.241, -18.467], dtype=float)
UPPER_INSERT_INDEX = 9
LOWER_INSERT_INDEX = 12
UPPER_APPROACH_INDEX = 7
# Approach points 7 and 8 use twice the usual joint speed.
APPROACH_DOUBLE_SPEED_POINTS = (7, 8)
LOWER_APPROACH_INDEX = 11
HEAD_LOOK_POINT = 3
WRIST_LOOK_POINT = 6
# Mechanical joint-6 box. Do not add the old 58° software cap.
J6_LIMIT_DEG = 60.0
STANDOFF_M = 0.020
# Measured bit length. The stored teaching vector is about 260 mm and points
# the wrong way. The live tip is the one that meets the visual hole at the
# taught seated joints: a few millimetres off the flange axis, 154 mm out.
DRILL_LENGTH_M = 0.120
DRILL_TIP_IN_FLANGE_M = np.array([0.003, 0.006, 0.154], dtype=float)
# A larger lateral means the hole or the tip is wrong. Do not follow it.
VISUAL_LATERAL_LIMIT_M = 0.015
VISUAL_AHEAD_MIN_M = 0.002
VISUAL_AHEAD_MAX_M = 0.025
# Old one-shot nudge. The live insertion does not use these.
INSERT_FEED_M = 0.010
HOLE_RED_M = 0.003
HOLE_GREEN_M = 0.003
# Result-image axes: red is the hole pose +X, green points from the upper hole
# toward the lower hole. Both perceived holes move 1 mm along +red and 2 mm
# opposite the green arrow. The upper hole moves another 2 mm along +red.
# The lower hole moves another 1 mm along +red.
HOLE_RED_SHIFT_M = 0.001
HOLE_UPPER_RED_EXTRA_M = 0.002
HOLE_LOWER_RED_EXTRA_M = 0.001
HOLE_GREEN_SHIFT_M = -0.002
# Every joint waypoint uses this multiple of --speed-deg-s.
TRAJECTORY_SPEED_SCALE = 1.5
# Look, then slide at most this far in the plane normal to the drill.
ALIGN_TOL_M = 0.002
ALIGN_STEP_M = 0.003
# One slide of the known hole. Fall back to this if that slide exceeds joint 6.
ALIGN_CHUNK_M = 0.015
# Feed along the drill that is already in the hand. Stop short of a long plunge.
FEED_CHUNK_M = 0.005
MAX_FEED_M = 0.060
SEAT_PAST_M = 0.003
# Contact this far from the hole is the tile face. Closer than this is the screw.
FACE_MISS_M = 0.008
PROBE_STEP_M = 0.001
HIT_RETRACT_M = 0.002
SEARCH_RADIUS_M = 0.003
SEARCH_STEP_M = 0.001
ENTRY_CLEAR_M = 0.003
SPIRAL_RADIUS_M = 0.002
DEFAULT_PITCH_M = 0.001


def coarse_rows():
    rows = [np.asarray(row, dtype=float) for row in COARSE_RIGHT_DEG]
    if len(rows) != 20 or any(row.shape != (7,) or not np.isfinite(row).all() for row in rows):
        raise ValueError("Coarse path must be 20 finite right-arm poses")
    return rows


def coarse_segments():
    """Joint waypoints that stop before each in-hole pose, then finish at the last point."""
    rows = coarse_rows()
    return {
        "upper_approach": rows[:UPPER_APPROACH_INDEX + 1],
        "between": rows[UPPER_INSERT_INDEX + 1:LOWER_APPROACH_INDEX + 1],
        "return": rows[LOWER_INSERT_INDEX + 1:],
        "upper_insert": rows[UPPER_INSERT_INDEX],
        "lower_insert": rows[LOWER_INSERT_INDEX],
        "home": rows[-1],
    }


def _arm_segment_seconds(start_deg, end_deg, speed_deg_s, acceleration_deg_s2, minimum):
    delta_rad = np.deg2rad(float(np.max(np.abs(np.asarray(end_deg, dtype=float) - np.asarray(start_deg, dtype=float)))))
    return max(
        float(minimum),
        1.875 * delta_rad / np.deg2rad(float(speed_deg_s)),
        np.sqrt((10. / np.sqrt(3.)) * delta_rad / np.deg2rad(float(acceleration_deg_s2))),
    )


def _blend(fraction):
    t = float(np.clip(fraction, 0., 1.))
    return t ** 3 * (10. - 15. * t + 6. * t * t)


class LeftTrayMotion:
    """Left-arm tray carry and return, sampled from the right arm's control loop."""

    def __init__(self, carry_deg=LEFT_CARRY_DEG, return_deg=LEFT_RETURN_DEG):
        self.carry = [np.asarray(row, dtype=float) for row in carry_deg]
        self.back = [np.asarray(row, dtype=float) for row in return_deg]
        self.phase = "idle"
        self.closed = False
        self.released = False
        self.pose = None
        self._queue = []
        self._which = None
        self._index = 0
        self._retract = False
        self._retract_point = 1
        self._retract_at = None
        self._from = None
        self._to = None
        self._t0 = None
        self._duration = None
        self._pause_until = None

    def start(self, now, pose_deg):
        self.pose = np.asarray(pose_deg, dtype=float).reshape(7).copy()
        self._which = "carry"
        self._queue = list(self.carry)
        self._index = 0
        self._retract = False
        self._retract_at = None
        self._begin(now)
        print("右臂已到第 3 点，左臂开始抓托盘，速度 15%。", flush=True)

    def request_retract(self, now, point=1):
        """Keep the left arm still, then retract after LEFT_RETRACT_DELAY_SEC."""
        self._retract = True
        self._retract_point = int(point)
        self._retract_at = float(now) + LEFT_RETRACT_DELAY_SEC
        if self.phase == "hold" and float(now) >= self._retract_at:
            self._begin_retract(now)

    def sample(self, now):
        if self.pose is None:
            raise RuntimeError("左臂托盘轨迹还没有起点")
        if (self.phase == "hold" and self._retract and self._retract_at is not None
                and float(now) >= self._retract_at):
            self._begin_retract(now)
        if self.phase == "pause" and now >= self._pause_until:
            self._begin(now)
        if self.phase != "run":
            return self.pose.copy()
        fraction = (float(now) - self._t0) / self._duration
        self.pose = (1. - _blend(fraction)) * self._from + _blend(fraction) * self._to
        if fraction >= 1.:
            self.pose = self._to.copy()
            self._arrived(now)
        return self.pose.copy()

    def _begin_retract(self, now):
        self._which = "back"
        self._queue = list(self.back)
        self._index = 0
        self._retract = False
        print(f"左臂已停 {LEFT_RETRACT_DELAY_SEC:g} 秒，开始撤回托盘。", flush=True)
        self._begin(now)

    def _begin(self, now):
        if not self._queue:
            if self._which == "carry":
                self.phase = "hold"
                print("左臂停在接瓦片的位置。右臂到达返回点后继续走。"
                      f"左臂再停 {LEFT_RETRACT_DELAY_SEC:g} 秒才撤回。",
                      flush=True)
                if (self._retract and self._retract_at is not None
                        and float(now) >= self._retract_at):
                    self._begin_retract(now)
            else:
                self.phase = "done"
                print("左臂已撤回。", flush=True)
            return
        goal = self._queue.pop(0)
        self._index += 1
        self._from = self.pose.copy()
        self._to = np.asarray(goal, dtype=float)
        self._duration = _arm_segment_seconds(
            self._from, self._to, LEFT_SPEED_DEG_S, 20., 0.8)
        self._t0 = float(now)
        self.phase = "run"
        name = "托盘" if self._which == "carry" else "撤回"
        print(f"左臂{name}{self._index}，约 {self._duration:.1f} s", flush=True)

    def _arrived(self, now):
        if self._which == "carry" and self._index == LEFT_CLOSE_AT:
            self.closed = True
            print("左夹爪闭合，之后保持闭合。", flush=True)
        if self._which == "back" and self._index == LEFT_OPEN_AT:
            self.closed = False
            self.released = True
            self.phase = "pause"
            self._pause_until = float(now) + LEFT_OPEN_PAUSE_SEC
            print("左夹爪松开，停 1 秒。", flush=True)
            return
        self._begin(now)


def j6_allowed(joints_deg, ceiling_deg):
    """Reject a wrist pose closer to ±60° than the taught insertion."""
    return abs(float(np.asarray(joints_deg, dtype=float)[5])) <= abs(float(ceiling_deg)) + 0.05


def ik_limit_text(kine, ik_type, pose_m, seed_deg):
    """Which joint the solver put past the limit that applies at that pose."""
    target = np.array(pose_m, dtype=float, copy=True)
    target[:3, 3] *= 1000.0
    solved = _call_ik(kine, ik_type, target.reshape(-1).tolist(), [float(v) for v in seed_deg])
    if not solved:
        return "逆解没有返回"
    joints = [float(v) for v in solved.get_output_ret_joint()]
    low = [float(v) for v in solved.get_output_run_lmt_negative()]
    high = [float(v) for v in solved.get_output_run_lmt_positive()]
    tags = [bool(v) for v in solved.get_output_jnt_exd_tags()]
    parts = []
    for index, flagged in enumerate(tags):
        if not flagged:
            continue
        parts.append(
            f"第{index + 1}关节 {joints[index]:.1f}°，该姿态下允许 {low[index]:.1f}° 到 {high[index]:.1f}°")
    if parts:
        return "；".join(parts)
    if solved.get_output_is_out_range() or any(solved.get_output_is_deg()):
        return "逆解超范围或在奇异点"
    return "逆解不可达"


def solve_guarded_flange(kine, ik_type, flange, seed_deg, ceiling_deg, limit_deg=35.):
    solved = _solve_step(kine, ik_type, flange, seed_deg, limit_deg, 0.5)
    if solved is None or not j6_allowed(solved, ceiling_deg):
        return None
    return np.asarray(solved, dtype=float)


def joint_limit_overshoot(joints_deg, low_deg, high_deg):
    """Degrees each joint sits outside its reported window. Inside is zero."""
    joints = np.asarray(joints_deg, dtype=float)
    low = np.asarray(low_deg, dtype=float)
    high = np.asarray(high_deg, dtype=float)
    return np.maximum(np.maximum(low - joints, joints - high), 0.0)


def solve_seated_flange(kine, ik_type, flange, seed_deg, ceiling_deg, limit_deg=12., overshoot_deg=2.):
    """Solve one insertion from the facing joints.

    Joint 6 near 58° shrinks the reported joint-7 window. The facing pose is
    already outside that window, and a solution a couple of degrees past it
    still stays next to the joints the arm is holding.
    """
    reference = [float(v) for v in seed_deg]
    target = np.array(flange, dtype=float, copy=True)
    target[:3, 3] *= 1000.0
    solved = _call_ik(kine, ik_type, target.reshape(-1).tolist(), reference)
    if not solved or solved.get_output_is_out_range() or any(solved.get_output_is_deg()):
        return None
    joints = np.array([float(v) for v in solved.get_output_ret_joint()], dtype=float)
    if joints.shape != (7,) or not np.isfinite(joints).all() or abs(float(joints[3])) < 0.5:
        return None
    if float(np.max(np.abs(joints - np.asarray(reference, dtype=float)))) > float(limit_deg):
        return None
    if not j6_allowed(joints, ceiling_deg) or _limit_margin(joints) < 0.5:
        return None
    low = [float(v) for v in solved.get_output_run_lmt_negative()]
    high = [float(v) for v in solved.get_output_run_lmt_positive()]
    overshoot = joint_limit_overshoot(joints, low, high)
    if float(np.max(overshoot)) > float(overshoot_deg):
        return None
    check = np.asarray(kine.fk(joints.tolist()), dtype=float)
    if check.shape != (4, 4) or not np.isfinite(check).all():
        return None
    check[:3, 3] /= 1000.0
    translation = np.linalg.norm(check[:3, 3] - np.asarray(flange, dtype=float)[:3, 3]) * 1000.0
    cosine = np.clip((np.trace(check[:3, :3].T @ flange[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)
    if translation > 2.0 or np.rad2deg(np.arccos(cosine)) > 1.0:
        return None
    worst = int(np.argmax(overshoot))
    if float(overshoot[worst]) > 0.05:
        print(f"第{worst + 1}关节 {joints[worst]:.1f}°，比该姿态限位超出 {overshoot[worst]:.1f}°，"
              "按这组关节塞入。", flush=True)
    return joints


def _unit(vector):
    axis = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-8:
        raise ValueError("Direction is degenerate")
    return axis / norm


def backup_flange(flange, direction, distance_m):
    """Move the flange back along direction. Negative distance goes forward."""
    goal = np.array(flange, copy=True)
    goal[:3, 3] = np.asarray(flange, dtype=float)[:3, 3] - float(distance_m) * _unit(direction)
    return goal


def plane_basis(direction):
    axis = _unit(direction)
    helper = np.array([1., 0., 0.]) if abs(axis[0]) < 0.9 else np.array([0., 1., 0.])
    lateral = np.cross(axis, helper)
    lateral = lateral / np.linalg.norm(lateral)
    normal = np.cross(axis, lateral)
    return lateral, normal


def translate_in_plane(flange, direction, along_u, along_v):
    lateral, normal = plane_basis(direction)
    goal = np.array(flange, copy=True)
    goal[:3, 3] = (np.asarray(flange, dtype=float)[:3, 3]
                   + float(along_u) * lateral + float(along_v) * normal)
    return goal


def hole_outward_axis(hole_pose, camera_axis):
    """Hole Z pointing back toward the camera. The bit approaches the other way."""
    axis = _unit(np.asarray(hole_pose, dtype=float)[:3, 2])
    if float(np.dot(axis, _unit(camera_axis))) > 0:
        axis = -axis
    return axis


def align_rotation(rotation, tool_direction, target_direction):
    """Rotate the flange so tool_direction, expressed in that flange, points along target_direction."""
    rotation = np.asarray(rotation, dtype=float)[:3, :3]
    source = _unit(rotation @ _unit(tool_direction))
    target = _unit(target_direction)
    cross = np.cross(source, target)
    sine = float(np.linalg.norm(cross))
    cosine = float(np.clip(np.dot(source, target), -1., 1.))
    if sine < 1e-8:
        if cosine > 0:
            return rotation
        helper = np.array([1., 0., 0.]) if abs(source[0]) < 0.9 else np.array([0., 1., 0.])
        axis = _unit(np.cross(source, helper))
        sine, cosine = 1., -1.
    else:
        axis = cross / sine
    skew = np.array([
        [0., -axis[2], axis[1]],
        [axis[2], 0., -axis[0]],
        [-axis[1], axis[0], 0.],
    ])
    return (np.eye(3) + skew * sine + skew @ skew * (1. - cosine)) @ rotation


def tip_on_axis(flange, tip):
    """Tip point and unit drill direction. Both stay in the flange's frame."""
    flange = np.asarray(flange, dtype=float)
    tip = np.asarray(tip, dtype=float)
    direction = _unit(flange[:3, :3] @ tip)
    point = flange[:3, 3] + flange[:3, :3] @ tip
    return point, direction


def hole_axis_miss(flange, tip, hole_point):
    """Perpendicular miss from the current drill axis to the hole, and the distance still ahead.

    ahead is positive when the hole is in front of the tip. The rotation is not
    changed: a lateral translation makes the axis pass through the hole.
    """
    point, direction = tip_on_axis(flange, tip)
    delta = np.asarray(hole_point, dtype=float).reshape(3) - point
    ahead = float(delta @ direction)
    lateral = delta - ahead * direction
    return lateral, ahead, direction


def clamp_translation(vector, step_m):
    """Shorten vector to step_m. A shorter vector is returned unchanged."""
    vector = np.asarray(vector, dtype=float)
    length = float(np.linalg.norm(vector))
    step = float(step_m)
    if step <= 0 or not np.isfinite(step):
        raise ValueError("Step must be positive")
    if length < 1e-12 or length <= step:
        return vector
    return vector * (step / length)


def shift_flange(flange, translation):
    """Same orientation, origin moved by translation."""
    goal = np.array(flange, copy=True)
    goal[:3, 3] = np.asarray(flange, dtype=float)[:3, 3] + np.asarray(translation, dtype=float)
    return goal


def camera_ray(flange, flange_cam, intrinsics_k, pixel):
    """Origin and unit direction of a pixel ray, in the same frame as flange."""
    matrix = np.asarray(intrinsics_k, dtype=float)
    u, v = float(pixel[0]), float(pixel[1])
    ray = _unit([(u - matrix[0, 2]) / matrix[0, 0], (v - matrix[1, 2]) / matrix[1, 1], 1.])
    pose = np.asarray(flange, dtype=float) @ np.asarray(flange_cam, dtype=float)
    return pose[:3, 3], pose[:3, :3] @ ray


def ray_hit_plane(origin, direction, plane_point, plane_normal, near_m=0.05, far_m=0.6):
    """Where a ray meets a plane, or None when the hit is behind the camera or too far."""
    direction = _unit(direction)
    normal = _unit(plane_normal)
    denom = float(np.dot(direction, normal))
    if abs(denom) < 1e-8:
        return None
    distance = float(np.dot(np.asarray(plane_point, dtype=float) - origin, normal) / denom)
    if distance < float(near_m) or distance > float(far_m):
        return None
    return np.asarray(origin, dtype=float) + distance * direction


def hole_pixels_from_payload(payload):
    """YOLO hole pixels. Present even when the tile pose was rejected."""
    if payload.get("mode") != "holes":
        return []
    found = []
    for item in list(payload.get("detections") or []) + list(payload.get("items") or []):
        raw = item.get("pixel_xy")
        if raw is None:
            continue
        pixel = np.asarray(raw, dtype=float)
        if pixel.shape != (2,) or not np.isfinite(pixel).all():
            continue
        found.append({
            "pixel_xy": [float(pixel[0]), float(pixel[1])],
            "name": str(item.get("name", "")),
            "id": str(item.get("id", "")),
        })
    return found


def hole_from_pixels(flange, flange_cam, intrinsics_k, pixels, plane_point, plane_normal,
                     hint_m, max_pixel=120., max_m=0.025):
    """Intersect the YOLO pixel nearest the known hole with that hole's plane.

    The tile pose is not required. A pixel far from the projected hole is ignored.
    """
    pose = np.asarray(flange, dtype=float) @ np.asarray(flange_cam, dtype=float)
    hint = np.ones(4)
    hint[:3] = np.asarray(hint_m, dtype=float).reshape(3)
    local = np.linalg.inv(pose) @ hint
    if float(local[2]) < 0.05:
        return None
    matrix = np.asarray(intrinsics_k, dtype=float)
    hint_px = np.array([
        matrix[0, 0] * local[0] / local[2] + matrix[0, 2],
        matrix[1, 1] * local[1] / local[2] + matrix[1, 2],
    ])
    best = None
    for item in pixels:
        pixel = np.asarray(item["pixel_xy"], dtype=float)
        distance = float(np.linalg.norm(pixel - hint_px))
        if distance > float(max_pixel):
            continue
        if best is None or distance < best[0]:
            best = (distance, pixel, item)
    if best is None:
        return None
    origin, direction = camera_ray(flange, flange_cam, intrinsics_k, best[1])
    hit = ray_hit_plane(origin, direction, plane_point, plane_normal)
    if hit is None or float(np.linalg.norm(hit - hint[:3])) > float(max_m):
        return None
    return {"point": hit, "pixel_xy": [float(best[1][0]), float(best[1][1])],
            "pixel_distance": best[0], "hole": best[2]}


def seat_from_hole(flange, tip, hole_point, lateral_limit_m=VISUAL_LATERAL_LIMIT_M,
                   ahead_min_m=VISUAL_AHEAD_MIN_M, ahead_max_m=VISUAL_AHEAD_MAX_M):
    """Slide the current drill onto the hole, then advance along that drill.

    The flange rotation stays as it is. Only the hole position is used.
    Returns None when the miss is too large to be a small correction.
    """
    lateral, ahead, direction = hole_axis_miss(flange, tip, hole_point)
    miss = float(np.linalg.norm(lateral))
    if miss > float(lateral_limit_m) or not float(ahead_min_m) <= ahead <= float(ahead_max_m):
        return None
    aimed = shift_flange(flange, lateral)
    seated = backup_flange(aimed, direction, -ahead)
    return {"aimed": aimed, "seated": seated, "lateral_m": miss, "ahead_m": float(ahead)}


def nearest_base_hole(holes, reference_m, max_m=0.025):
    """Hole whose base position is closest to reference_m, or None past max_m."""
    reference = np.asarray(reference_m, dtype=float).reshape(3)
    best = None
    for hole in holes:
        point = np.asarray(hole["pose"], dtype=float)[:3, 3]
        distance = float(np.linalg.norm(point - reference))
        if best is None or distance < best[0]:
            best = (distance, point, hole)
    if best is None or best[0] > float(max_m):
        return None
    return {"point": best[1], "distance_m": best[0], "hole": best[2]}


def spiral_ring(radius_m=SPIRAL_RADIUS_M, count=8):
    """Eight points on a circle, in the plane perpendicular to the drill."""
    radius = float(radius_m)
    count = int(count)
    if radius <= 0 or count < 4:
        raise ValueError("Spiral radius must be positive and the ring needs at least 4 points")
    return [
        (radius * float(np.cos(2. * np.pi * index / count)),
         radius * float(np.sin(2. * np.pi * index / count)))
        for index in range(count)
    ]


def hole_arrow_nudge(flange, hole_pose, camera_axis, feed_m=INSERT_FEED_M, red_m=HOLE_RED_M, green_m=HOLE_GREEN_M):
    """Move 10 mm into the tile, 3 mm along the red axis, and 3 mm along the green axis.

    Red and green are the axes drawn on the result image. The flange rotation
    stays as it is. The 50 mm gap is not traversed.
    """
    flange = np.asarray(flange, dtype=float)
    rotation = np.asarray(hole_pose, dtype=float)[:3, :3]
    into = -hole_outward_axis(hole_pose, camera_axis)
    shift = (float(feed_m) * into
             + float(red_m) * rotation[:, 0]
             + float(green_m) * rotation[:, 1])
    goal = np.array(flange, copy=True)
    goal[:3, 3] = flange[:3, 3] + shift
    return goal, shift


def taught_lateral_poses(taught_flange, tip, hole_point, standoff_m=STANDOFF_M):
    """Keep the taught rotation and drill axis.

    The perceived hole only moves the tip in the plane perpendicular to that
    axis. Depth along the axis stays at the taught tip. The parked pose is
    standoff_m back along the same axis.
    """
    taught_flange = np.asarray(taught_flange, dtype=float)
    tip = np.asarray(tip, dtype=float)
    axis = _unit(taught_flange[:3, :3] @ tip)
    taught_tip = taught_flange[:3, 3] + taught_flange[:3, :3] @ tip
    delta = np.asarray(hole_point, dtype=float).reshape(3) - taught_tip
    along = float(delta @ axis)
    lateral = delta - along * axis
    seated_tip = taught_tip + lateral
    parked_tip = seated_tip - float(standoff_m) * axis
    parked = flange_on_tip(taught_flange, tip, parked_tip)
    seated = flange_on_tip(taught_flange, tip, seated_tip)
    return parked, seated, axis, float(np.linalg.norm(lateral)), along


def flange_from_hole(reference_flange, hole_pose, tip, camera_axis, standoff_m=STANDOFF_M):
    """Park the drill tip outside a perceived hole. The taught joint pose is not used."""
    outward = hole_outward_axis(hole_pose, camera_axis)
    into = -outward
    rotation = align_rotation(np.asarray(reference_flange, dtype=float)[:3, :3], tip, into)
    tip_point = np.asarray(hole_pose, dtype=float)[:3, 3] + float(standoff_m) * outward
    goal = np.eye(4)
    goal[:3, :3] = rotation
    goal[:3, 3] = tip_point - rotation @ np.asarray(tip, dtype=float)
    return goal, into


def taught_standoff_flange(insert_flange, tag_flange, distance_m=STANDOFF_M):
    """Taught insertion orientation, tip backed up along the drill axis."""
    _origin, direction = drill_ray(insert_flange, tag_flange)
    return backup_flange(insert_flange, direction, distance_m), direction


def standoff_from_insertion(insert_flange, tag_flange, holes_base, distance_m=STANDOFF_M):
    """Lateral aim, then the same backup. Taught depth is not used as a joint target."""
    aimed = aim_insertion(insert_flange, tag_flange, holes_base)
    if aimed is None:
        return None
    _origin, direction = drill_ray(insert_flange, tag_flange)
    goal = backup_flange(aimed["goal"], direction, distance_m)
    return {"id": aimed["id"], "perp_m": aimed["perp_m"], "goal": goal,
            "seated": aimed["goal"], "direction": direction}


def search_offsets(radius_m=SEARCH_RADIUS_M, step_m=SEARCH_STEP_M):
    """Cross first, then the off-axis points of a square spiral, inside the radius."""
    step = float(step_m)
    radius = float(radius_m)
    if step <= 0 or radius < step:
        raise ValueError("Search step must be positive and no larger than the radius")
    count = int(round(radius / step))
    offsets = []
    for index in range(1, count + 1):
        distance = index * step
        offsets.extend([(distance, 0.), (-distance, 0.), (0., distance), (0., -distance)])
    for ring in range(1, count + 1):
        for ix in range(-ring, ring + 1):
            for iy in range(-ring, ring + 1):
                if max(abs(ix), abs(iy)) != ring or ix == 0 or iy == 0:
                    continue
                point = (ix * step, iy * step)
                if point[0] ** 2 + point[1] ** 2 <= radius ** 2 + 1e-12:
                    offsets.append(point)
    return offsets


def contact_seen(error_deg, baseline_deg, jump_deg=0.8, absolute_deg=1.5):
    """A sudden tracking-error rise means the bit is on the tile, not in the slot."""
    return float(error_deg) > max(float(absolute_deg), float(baseline_deg) + float(jump_deg))


def pitch_distances(distance_m, pitch_m):
    """Positive retreat steps that add up to distance_m, each at most one pitch."""
    distance = float(distance_m)
    pitch = float(pitch_m)
    if pitch <= 0 or distance < 0 or not np.isfinite(distance) or not np.isfinite(pitch):
        raise ValueError("Pitch and retreat distance must be finite, and pitch must be positive")
    if distance == 0:
        return []
    count = int(np.ceil(distance / pitch - 1e-9))
    steps = [pitch] * (count - 1)
    steps.append(distance - pitch * (count - 1))
    return steps


def load_tray_joints(taught):
    """Left-arm waypoints that bring the open gripper above the tray."""
    raw = taught.get("tray_joints_deg")
    if not raw:
        raise ValueError("Teaching file needs tray_joints_deg")
    return [_finite_joints(item, "Tray joints") for item in raw]


def load_tray_carry_joints(taught):
    """Left-arm waypoints after the tray grasp. The gripper stays closed."""
    raw = taught.get("tray_carry_joints_deg")
    if not raw:
        raise ValueError("Teaching file needs tray_carry_joints_deg")
    return [_finite_joints(item, "Tray carry joints") for item in raw]


def side_targets(current, waypoints_deg, side):
    """Full joint targets. The arm that is not moving keeps the joints in current."""
    current = np.asarray(current, dtype=float)
    if current.shape != (14,) or not np.isfinite(current).all():
        raise ValueError("Need 14 finite joints")
    if side == "left":
        span, label = slice(0, 7), "Tray joints"
    elif side == "right":
        span, label = slice(7, 14), "View joints"
    else:
        raise ValueError("Side must be left or right")
    targets = []
    for joints in waypoints_deg:
        target = current.copy()
        target[span] = np.deg2rad(_finite_joints(joints, label))
        targets.append(target)
    return targets


def view_targets(current, waypoints_deg):
    """Full joint targets. Left joints are copied and are not part of the motion."""
    return side_targets(current, waypoints_deg, "right")


def path_travel_deg(current, targets, span=slice(7, 14)):
    """Largest step of one arm between consecutive waypoints, in degrees."""
    points = [np.asarray(current, dtype=float)] + [np.asarray(target, dtype=float) for target in targets]
    if any(point.shape != (14,) for point in points):
        raise ValueError("Need 14 joints in every waypoint")
    steps = [float(np.rad2deg(np.max(np.abs(end[span] - start[span]))))
             for start, end in zip(points, points[1:])]
    if not steps:
        raise ValueError("Trajectory is empty")
    return max(steps)


def load_samples(taught):
    """Taught grasps. A legacy single pose is one sample."""
    if "samples" in taught:
        raw = taught["samples"]
        if not raw:
            raise ValueError("No taught samples")
    elif "reference_joints_deg" in taught and "T_tag_flange" in taught:
        raw = [{"joints_deg": taught["reference_joints_deg"], "T_tag_flange": taught["T_tag_flange"]}]
    else:
        raise ValueError("Teaching file needs samples or one T_tag_flange")
    samples = []
    for item in raw:
        samples.append({
            "joints_deg": _finite_joints(item["joints_deg"], "Taught joints"),
            "T_tag_flange": load_matrix(item["T_tag_flange"]),
        })
    return samples


def span_references(joints, step_deg=15.):
    """Joint references along the chain of demonstrations, ordered by the joint that moves most."""
    rows = np.asarray(joints, dtype=float)
    if rows.ndim != 2 or rows.shape[1] != 7 or len(rows) < 1 or not np.isfinite(rows).all():
        raise ValueError("Need one or more taught joint vectors")
    if not np.isfinite(step_deg) or step_deg <= 0:
        raise ValueError("Span step must be positive")
    if len(rows) == 1:
        return [rows[0].tolist()]
    axis = int(np.argmax(np.max(rows, axis=0) - np.min(rows, axis=0)))
    ordered = rows[np.argsort(rows[:, axis])]
    references = [ordered[0]]
    for start, end in zip(ordered[:-1], ordered[1:]):
        steps = max(1, int(np.ceil(float(np.max(np.abs(end - start))) / float(step_deg))))
        for index in range(1, steps + 1):
            references.append(start + (end - start) * (index / steps))
    return [row.tolist() for row in references]


def solve_near(kine, ik_type, pose_m, reference_deg, max_delta_deg=40.):
    """Solve toward one reference and reject a branch that leaves that posture."""
    reference = _finite_joints(reference_deg, "IK reference")
    if not np.isfinite(max_delta_deg) or max_delta_deg <= 0:
        raise ValueError("Joint match tolerance must be positive")
    target = np.array(pose_m, dtype=float, copy=True)
    target[:3, 3] *= 1000.0
    solved = _call_ik(kine, ik_type, target.reshape(-1).tolist(), reference)
    joints = _accepted_joints(solved, kine, pose_m)
    if joints is None:
        return None
    if float(np.max(np.abs(np.asarray(joints) - np.asarray(reference)))) > max_delta_deg:
        return None
    return joints


def choose_span_joints(kine, ik_type, pose_m, references, current_deg, max_delta_deg=40.):
    """Pick the demonstrated posture whose solution is closest to the live arm."""
    current = np.asarray(_finite_joints(current_deg, "Current joints"))
    found = []
    for reference in references:
        if abs(float(reference[3])) < 0.5:
            continue
        joints = solve_near(kine, ik_type, pose_m, reference, max_delta_deg)
        if joints is not None:
            found.append(joints)
    if not found:
        return None
    return min(found, key=lambda joints: float(np.max(np.abs(np.asarray(joints) - current))))


def plan_in_span(kine, ik_type, flange, flange_cam, cam_tag, samples, current_deg, retreats, max_delta_deg=40.):
    """Plan a grasp inside the taught joint span, then the longest drivable backup."""
    if len(samples) < 1 or len(retreats) < 1:
        raise ValueError("Need a taught sample and a retreat distance")
    kept = consistent_samples(samples)
    if len(kept) < len(samples):
        print(f"{len(samples) - len(kept)} 组示教和其余组差得比较多，已不用。"
              f"按剩下的 {len(kept)} 组到电钻。", flush=True)
    samples = kept
    current = np.asarray(_finite_joints(current_deg, "Current joints"))
    joint_rows = [sample["joints_deg"] for sample in samples]
    poses = [sample["T_tag_flange"] for sample in samples]
    blended = poses_agree(poses)
    if blended:
        shared = average_pose(poses)
        pairs = [(reference, shared) for reference in span_references(joint_rows)]
    else:
        pairs = list(zip(joint_rows, poses))
    solved = []
    for reference, tag_flange in pairs:
        if abs(float(reference[3])) < 0.5:
            continue
        grasp, _approach = grasp_poses(flange, flange_cam, cam_tag, tag_flange, retreats[0])
        joints = solve_near(kine, ik_type, grasp, reference, max_delta_deg)
        if joints is not None:
            solved.append((reference, tag_flange, grasp, joints))
    if not solved:
        position = np.round(np.asarray(pairs[0][1])[:3, 3] * 1000.0, 1).tolist()
        raise RuntimeError(f"示教姿势附近到不了抓取法兰。目标相对 Tag 的平移 mm {position}")
    reachable = []
    for reference, tag_flange, grasp, grasp_deg in solved:
        for retreat in retreats:
            _grasp, approach = grasp_poses(flange, flange_cam, cam_tag, tag_flange, retreat)
            approach_deg = solve_near(kine, ik_type, approach, reference, max_delta_deg)
            if approach_deg is None:
                approach_deg = solve_near(kine, ik_type, approach, grasp_deg, max_delta_deg)
            if approach_deg is not None:
                reachable.append((grasp, approach, grasp_deg, approach_deg, float(retreat)))
                break
        else:
            reachable.append((grasp, np.array(grasp, copy=True), grasp_deg, list(grasp_deg), 0.))
    if not reachable:
        raise RuntimeError("示教姿势附近的预抓取超出关节限位，20 mm 也到不了")
    if len(reachable) < len(solved):
        print(f"{len(solved) - len(reachable)} 组示教的预抓取超出腕关节限位，已改用仍能退开的一组。", flush=True)
    def _rank(item):
        # A backup that clears the drill comes before driving straight in.
        # Among those, stay near the live arm.
        return (0 if item[4] > 0 else 1,
                float(np.max(np.abs(np.asarray(item[2]) - current))))

    return min(reachable, key=_rank) + (blended,)


# Box limits from the controller. A target within a couple of degrees of a
# stop often never settles inside the 0.5° arrival window.
_JOINT_LOW = np.array([-170., -120., -170., -145., -170., -60., -90.])
_JOINT_HIGH = np.array([170., 120., 170., 60., 170., 60., 90.])


def _limit_margin(joints_deg):
    joints = np.asarray(joints_deg, dtype=float)
    return float(min(np.min(joints - _JOINT_LOW), np.min(_JOINT_HIGH - joints)))


def _solve_step(kine, ik_type, pose, seed_deg, limit_deg, margin_deg=2.):
    joints = solve_near(kine, ik_type, pose, seed_deg, limit_deg)
    if joints is None or _limit_margin(joints) < margin_deg:
        return None
    return np.asarray(joints, dtype=float)


def _finger_z(kine, joints_deg, offset):
    pose = flange_from_joints(kine, joints_deg)
    return float((pose[:3, 3] + pose[:3, :3] @ np.asarray(offset, dtype=float))[2])


def _segment_min_z(kine, start_deg, end_deg, offset, samples=8):
    """Lowest fingertip height along the joint interpolation, in metres."""
    start = np.deg2rad(np.asarray(start_deg, dtype=float))
    end = np.deg2rad(np.asarray(end_deg, dtype=float))
    from xrobotoolkit_teleop.hardware.marvin_teaching import interpolate
    lowest = _finger_z(kine, start_deg, offset)
    for index in range(1, samples + 1):
        joints = np.rad2deg(interpolate(start, end, index / samples))
        lowest = min(lowest, _finger_z(kine, joints, offset))
    return lowest


def _coalesce(kine, points, offset, floor, max_delta_deg=35.):
    """Drop intermediate joints when the shortcut stays above floor."""
    if len(points) <= 2:
        return list(points)
    kept = [np.asarray(points[0], dtype=float)]
    index = 0
    while index < len(points) - 1:
        best = index + 1
        probe = index + 1
        while probe < len(points):
            delta = float(np.max(np.abs(np.asarray(points[probe]) - np.asarray(points[index]))))
            high_enough = _segment_min_z(kine, points[index], points[probe], offset) + 1e-6 >= floor
            if delta <= max_delta_deg and high_enough:
                best = probe
                probe += 1
            else:
                break
        kept.append(np.asarray(points[best], dtype=float))
        index = best
    return kept


def _finger_in_tag(kine, joints_deg, tag, offset):
    pose = flange_from_joints(kine, joints_deg)
    finger = pose[:3, 3] + pose[:3, :3] @ np.asarray(offset, dtype=float)
    return tag[:3, :3].T @ (finger - tag[:3, 3])


def _flange_for_finger(tag, finger_tag, orient, offset):
    finger = tag[:3, 3] + tag[:3, :3] @ np.asarray(finger_tag, dtype=float)
    pose = np.eye(4)
    pose[:3, :3] = orient
    pose[:3, 3] = finger - orient @ np.asarray(offset, dtype=float)
    return pose


def _step_finger(kine, ik_type, seed, tag, finger_tag, orient, offset, limit_deg=28.):
    got = _solve_step(kine, ik_type, _flange_for_finger(tag, finger_tag, orient, offset), seed, limit_deg)
    if got is None:
        return None
    actual = _finger_in_tag(kine, got, tag, offset)
    return got, actual


def _climb_clear(kine, ik_type, seed_deg, grasp, tag_xyz, offset, clearance_m):
    """Raise the fingertips, then move over the drill. Height never drops."""
    seed = np.asarray(seed_deg, dtype=float)
    pose = flange_from_joints(kine, seed)
    goal_z = float(tag_xyz[2]) + float(clearance_m)
    goal_xy = np.asarray(grasp, dtype=float)[:2, 3]
    headings = [np.array([np.cos(angle), np.sin(angle)]) for angle in np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)]
    chain = [seed]
    for _ in range(80):
        finger_z = _finger_z(kine, seed, offset)
        remaining = float(np.linalg.norm(pose[:2, 3] - goal_xy))
        if finger_z >= goal_z - 1e-4 and remaining <= 0.015:
            return chain
        toward = goal_xy - pose[:2, 3]
        distance = float(np.linalg.norm(toward))
        trials = []
        if finger_z < goal_z:
            trials.append(np.array([0.0, 0.0, 0.015]))
            for heading in headings:
                trials.append(np.r_[heading * 0.02, 0.01])
        elif distance > 1e-4:
            direction = toward / distance
            for length in (0.025, 0.015, 0.008):
                if length < distance:
                    trials.append(np.r_[direction * length, 0.0])
            trials.append(np.r_[direction * min(0.015, distance), 0.015])
        best = None
        for delta in trials:
            nxt = np.array(pose, copy=True)
            nxt[:3, 3] = pose[:3, 3] + delta
            got = _solve_step(kine, ik_type, nxt, seed, 25.)
            if got is None:
                continue
            new_z = _finger_z(kine, got, offset)
            if new_z < finger_z - 0.004:
                continue
            if _segment_min_z(kine, seed, got, offset) < min(finger_z, new_z) - 0.01:
                continue
            moved_closer = float(np.linalg.norm(nxt[:2, 3] - tag_xyz[:2])) < float(np.linalg.norm(pose[:2, 3] - tag_xyz[:2])) - 0.004
            if finger_z < goal_z - 0.02 and moved_closer:
                continue
            extra = max(0.0, new_z - goal_z)
            xy_left = float(np.linalg.norm(nxt[:2, 3] - goal_xy))
            score = (min(new_z, goal_z), -xy_left, -extra, _limit_margin(got))
            if best is None or score > best[0]:
                best = (score, got, nxt)
        if best is None:
            return None
        seed = best[1]
        pose = best[2]
        chain.append(seed.copy())
    return chain if _finger_z(kine, seed, offset) >= goal_z - 1e-4 and float(np.linalg.norm(pose[:2, 3] - goal_xy)) <= 0.015 else None


# Open thumb, metres in the flange, relative to the middle-finger contact.
# The long fingertip spheres are not used: at the observation posture they
# swing into the drill model while the real fingers are still clear, and that
# cancelled every grasp. The thumb pad is the point that reached the chuck.
_HAND_SPHERES = (
    ("thumb", np.array([0.0397, 0.0588, -0.0427]), 0.014),
    ("thumb_pad", np.array([0.0071, 0.0491, 0.0208]), 0.016),
)
# Tag +Y points at the chuck. The tag sits on the side of the body, so the
# cylinders are behind the tag face. Lengths are along the green axis.
_DRILL_PARTS = (
    ("body", -0.11, 0.045, -0.030, 0.032),
    ("head", 0.050, 0.085, -0.018, 0.026),
)


def _drill_capsules(tag):
    origin = tag[:3, 3]
    rotation = tag[:3, :3]
    capsules = []
    for name, y0, y1, center_z, radius in _DRILL_PARTS:
        start = origin + rotation @ np.array([0.0, y0, center_z])
        end = origin + rotation @ np.array([0.0, y1, center_z])
        capsules.append((name, start, end, radius))
    return capsules


def _capsule_gap(center, reach, start, end):
    span = end - start
    length2 = float(np.dot(span, span))
    if length2 < 1e-12:
        closest = start
    else:
        fraction = float(np.clip(np.dot(center - start, span) / length2, 0.0, 1.0))
        closest = start + fraction * span
    return float(np.linalg.norm(center - closest)) - reach


def hand_drill_gap(flange_pose, tag, offset):
    """Clearance of the open hand from the drill body and chuck, in metres.

    Negative means the hand sphere is inside that part of the drill.
    """
    pose = np.asarray(flange_pose, dtype=float)
    contact = np.asarray(offset, dtype=float)
    gaps = {name: np.inf for name, *_rest in _DRILL_PARTS}
    for _label, local, radius in _HAND_SPHERES:
        center = pose[:3, 3] + pose[:3, :3] @ (contact + local)
        for name, start, end, reach in _drill_capsules(tag):
            gaps[name] = min(gaps[name], _capsule_gap(center, reach + radius, start, end))
    return float(gaps["head"]), float(gaps["body"])


def _segment_is_clear(kine, start_deg, end_deg, tag, offset, samples=8):
    """True when the open thumb stays outside the chuck along the segment."""
    from xrobotoolkit_teleop.hardware.marvin_teaching import interpolate
    start = np.deg2rad(np.asarray(start_deg, dtype=float))
    end = np.deg2rad(np.asarray(end_deg, dtype=float))
    for index in range(samples + 1):
        joints = np.rad2deg(interpolate(start, end, index / samples))
        head, _body = hand_drill_gap(flange_from_joints(kine, joints), tag, offset)
        if head < 0.0:
            return False
    return True


def _hand_points(kine, joints_deg, offset):
    """Fingertip and thumb positions in the arm base, metres."""
    pose = flange_from_joints(kine, joints_deg)
    contact = np.asarray(offset, dtype=float)
    finger = pose[:3, 3] + pose[:3, :3] @ contact
    thumb = pose[:3, 3] + pose[:3, :3] @ (contact + _HAND_SPHERES[-1][1])
    return finger, thumb


def _move_finger(kine, ik_type, seed, finger_xyz, orient, offset, limit_deg, margin_deg=2.):
    pose = np.eye(4)
    pose[:3, :3] = orient
    pose[:3, 3] = np.asarray(finger_xyz, dtype=float) - orient @ np.asarray(offset, dtype=float)
    return _solve_step(kine, ik_type, pose, seed, limit_deg, margin_deg)


def approach_from_above(kine, ik_type, joints_deg, grasp, tag, clearance_m=0.06, retreat_joints=()):
    """Lower the hand, then settle on the taught grasp.

    The view trajectory already holds the hand above the drill, so this does
    not lift or slide sideways. The returned joint vectors do not include the
    start pose. The last vector is the grasp.
    """
    del retreat_joints
    grasp = np.asarray(grasp, dtype=float)
    tag = np.asarray(tag, dtype=float)
    if tag.shape == (3,):
        raise ValueError("Need the full tag pose so the drill position is known")
    if grasp.shape != (4, 4) or tag.shape != (4, 4) or not np.isfinite(grasp).all() or not np.isfinite(tag).all():
        raise ValueError("Need a grasp pose and a tag pose")
    if not np.isfinite(clearance_m) or not 0.04 <= float(clearance_m) <= 0.25:
        raise ValueError("Finger clearance must be within [0.04, 0.25] m")
    offset = grasp[:3, :3].T @ (tag[:3, 3] - grasp[:3, 3])
    seed = np.asarray(_finite_joints(joints_deg, "Current joints"), dtype=float)
    orient = flange_from_joints(kine, seed)[:3, :3]
    chain = [seed]
    finger, _thumb = _hand_points(kine, seed, offset)
    floor = float(tag[2, 3])
    held_xy = np.array(finger[:2], copy=True)
    for _ in range(16):
        if finger[2] <= floor + 0.015:
            break
        got = None
        for drop in (0.02, 0.01):
            target = np.array([held_xy[0], held_xy[1], max(floor, finger[2] - drop)])
            for margin in (2.0, 0.5):
                got = _move_finger(kine, ik_type, seed, target, orient, offset, 30., margin)
                if got is not None:
                    break
            if got is not None:
                break
        if got is None:
            break
        new_finger, new_thumb = _hand_points(kine, got, offset)
        if new_finger[2] > finger[2] - 0.004:
            break
        if float(np.linalg.norm(new_finger[:2] - held_xy)) > 0.025:
            break
        if new_thumb[2] < floor - 0.02 and new_finger[2] > floor + 0.01:
            break
        seed, finger = got, new_finger
        chain.append(seed.copy())
    from xrobotoolkit_teleop.hardware.marvin_teaching import interpolate

    def _lowest_thumb(start_deg, end_deg):
        start = np.deg2rad(np.asarray(start_deg, dtype=float))
        end = np.deg2rad(np.asarray(end_deg, dtype=float))
        lowest = np.inf
        for sample in range(9):
            joints = np.rad2deg(interpolate(start, end, sample / 8.0))
            lowest = min(lowest, _hand_points(kine, joints, offset)[1][2])
        return lowest

    kept = [chain[0]]
    index = 0
    while index < len(chain) - 1:
        best = index + 1
        probe = index + 1
        while probe < len(chain):
            delta = float(np.max(np.abs(chain[probe] - chain[index])))
            ends = min(_hand_points(kine, chain[index], offset)[1][2], _hand_points(kine, chain[probe], offset)[1][2])
            if delta <= 25. and _lowest_thumb(chain[index], chain[probe]) >= ends - 0.01:
                best = probe
                probe += 1
            else:
                break
        kept.append(chain[best])
        index = best
    grasp_joints = _solve_step(kine, ik_type, grasp, kept[-1], 40., 0.)
    if grasp_joints is None:
        grasp_joints = _solve_step(kine, ik_type, grasp, kept[-1], 55., 0.)
    if grasp_joints is None:
        raise RuntimeError("下降后微调不到示教的抓取位置")
    kept.append(np.asarray(grasp_joints, dtype=float))
    return [row.tolist() for row in kept[1:]]


def flange_from_joints(kine, joints_deg):
    matrix = np.asarray(kine.fk([float(v) for v in joints_deg]), dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise RuntimeError("Forward kinematics failed")
    matrix[:3, 3] /= 1000.0
    return matrix


def camera_standoff(kine, ik_type, joints_deg, flange_cam, distances=(0.05, 0.04, 0.03)):
    """Joint pose looking at the drill, backed up from the taught grasp along the camera axis."""
    reference = _finite_joints(joints_deg, "Taught joints")
    flange = flange_from_joints(kine, reference)
    forward = np.asarray(flange_cam, dtype=float)[:3, 2]
    forward = forward / np.linalg.norm(forward)
    for distance in distances:
        if not np.isfinite(distance) or distance <= 0:
            raise ValueError("Standoff distance must be positive")
        retreat = np.eye(4)
        retreat[:3, 3] = -float(distance) * forward
        joints = solve_near(kine, ik_type, flange @ retreat, reference, 40.)
        if joints is not None:
            return joints, float(distance)
    raise RuntimeError("沿相机光轴退开后没有可停留的观察位")


def plan_arm(kine, ik_type, flange, flange_cam, cam_tag, tag_flange, reference_deg, retreats, extra_references=()):
    """Solve the grasp, then the longest backup along the camera axis that is drivable."""
    if len(retreats) < 1:
        raise ValueError("Need at least one retreat distance")
    grasp, _approach = grasp_poses(flange, flange_cam, cam_tag, tag_flange, retreats[0])
    grasp_deg = solve_flange(kine, ik_type, grasp, reference_deg, extra_references)
    for retreat in retreats:
        _grasp, approach = grasp_poses(flange, flange_cam, cam_tag, tag_flange, retreat)
        try:
            approach_deg = solve_flange(kine, ik_type, approach, reference_deg, extra_references)
        except RuntimeError:
            continue
        return grasp, approach, grasp_deg, approach_deg, float(retreat)
    raise RuntimeError("预抓取沿相机光轴退开后仍然超出关节限位，20 mm 也到不了")


def _flange_module():
    path = Path(__file__).with_name("publish_right_flange.py")
    spec = importlib.util.spec_from_file_location("publish_right_flange", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-ip", default="192.168.1.190")
    parser.add_argument("--rs00-can", default="can1")
    parser.add_argument("--rs00-node-id", type=int, default=127)
    parser.add_argument("--rs00-torque-nm", type=float, default=5.)
    parser.add_argument("--rs00-reverse", action="store_true")
    parser.add_argument(
        "--left-rgd-port",
        default="/dev/serial/by-id/usb-FTDI_FT232R_USB_UART_BG02Q6HZ-if00-port0")
    parser.add_argument("--left-rgd-force", type=int, default=95)
    parser.add_argument("--left-rgd-speed", type=int, default=50)
    parser.add_argument("--tag", default="forward", choices=("forward", "reverse"))
    parser.add_argument("--eye", type=Path, default=HOLE_EYE)
    parser.add_argument("--hole-eye", type=Path, default=HOLE_EYE)
    parser.add_argument("--head-eye", type=Path, default=HEAD_EYE)
    parser.add_argument("--grasp", type=Path, default=CALIB_DIR / "grasp_forward.json")
    parser.add_argument("--retreat-m", type=float, default=0.08)
    parser.add_argument("--pitch-mm", type=float, default=DEFAULT_PITCH_M * 1000.)
    parser.add_argument("--loosen-sec", type=float, default=3.)
    parser.add_argument("--trigger-topic", default="/kexuedao/right_arm/image_perception/trigger")
    parser.add_argument("--result-topic", default="/kexuedao/right_arm/image_perception/result")
    parser.add_argument("--head-trigger-topic", default="/kexuedao/head/image_perception/trigger")
    parser.add_argument("--head-result-topic", default="/kexuedao/head/image_perception/result")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--allow-large-move", action="store_true")
    parser.add_argument("--speed-deg-s", type=float, default=10.)
    parser.add_argument("--acceleration-deg-s2", type=float, default=20.)
    parser.add_argument("--speed-ratio", type=int, default=10)
    parser.add_argument("--control-rate-hz", type=float, default=50.)
    args = parser.parse_args()
    if not 0 < args.retreat_m <= 0.2:
        parser.error("--retreat-m must be within (0, 0.2]")
    if not 0.2 <= args.pitch_mm <= 3. or not 0.5 <= args.loosen_sec <= 8.:
        parser.error("--pitch-mm must be 0.2..3 and --loosen-sec must be 0.5..8")
    if not 1 <= args.speed_ratio <= 20 or not 0 < args.speed_deg_s <= 20:
        parser.error("Speed ratio must be 1..20 and joint speed must be within (0, 20] deg/s")
    if not 1 <= args.rs00_node_id <= 127 or not np.isfinite(args.rs00_torque_nm) or not 0 < args.rs00_torque_nm <= 10:
        parser.error("RS00 node must be 1..127 and torque must be within (0, 10] N.m")

    with open(args.eye) as stream:
        eye = json.load(stream)
    with open(args.grasp) as stream:
        taught = json.load(stream)
    flange_cam = load_matrix(eye["T_flange_cam"])
    hole_flange_cam, hole_eye_method = load_hole_eye(args.hole_eye)
    head_base_cam, head_spread = load_head_eye(args.head_eye)
    samples = load_samples(taught)

    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String
    from xrobotoolkit_teleop.hardware.interface.marvin import MarvinInterface
    from xrobotoolkit_teleop.hardware.marvin_teaching import segment_duration, interpolate
    from xrobotoolkit_teleop.utils.marvin_model import build_marvin_urdf, default_sdk_root, joint_limits

    flange_tools = _flange_module()
    kine = flange_tools.load_kine(default_sdk_root())
    ik_type = kine.ik.__func__.__globals__["FX_InvKineSolvePara"]
    directory, urdf = build_marvin_urdf()

    class Perception(Node):
        def __init__(self):
            super().__init__("grasp_drill")
            self.latest = {}
            self.cameras = {
                "wrist": (args.trigger_topic, args.result_topic),
                "head": (args.head_trigger_topic, args.head_result_topic),
            }
            self.trigger_pubs = {}
            for name, (trigger, result) in self.cameras.items():
                self.create_subscription(String, result, lambda message, name=name: self._save(name, message), 10)
                self.trigger_pubs[name] = self.create_publisher(String, trigger, 10)

        def _save(self, name, message):
            self.latest[name] = json.loads(message.data)

        def wait_for_vision(self):
            deadline = time.monotonic() + 30.
            last_note = 0.
            while time.monotonic() < deadline:
                rclpy.spin_once(self, timeout_sec=0.1)
                missing = []
                for name, (trigger, result) in self.cameras.items():
                    if self.count_subscribers(trigger) <= 0 or self.count_publishers(result) <= 0:
                        missing.append(name)
                if not missing:
                    return
                now = time.monotonic()
                if now - last_note >= 2.:
                    print(f"还在等感知节点：{', '.join(missing)}。", flush=True)
                    last_note = now
            raise RuntimeError(
                "感知节点没有连上：" + ", ".join(missing)
                + "。确认右臂和头部视觉节点正在运行，且本终端未设置 PYTHONNOUSERSITE，ROS_DOMAIN_ID 与视觉节点一致")

        def detect(self, tag, progress=None, source="wrist", require_pose=True):
            previous = self.latest.get(source)
            publisher = self.trigger_pubs[source]
            started = time.monotonic()
            deadline = started + 90.
            last_pub = 0.
            announced = False
            told_wait = False
            matched = False
            last_check = 0.
            while time.monotonic() < deadline:
                if progress is not None:
                    progress()
                now = time.monotonic()
                # Subscription count can stall. Check it sparsely, and keep the
                # arm heartbeat on either side of the spin.
                if now - last_check >= 0.5:
                    matched = publisher.get_subscription_count() > 0
                    last_check = now
                    if progress is not None:
                        progress()
                # One publish is lost if the vision node is restarting. Resend
                # only while a subscriber is matched, and not on every spin.
                if matched and now - last_pub >= 8.:
                    publisher.publish(String(data=tag))
                    last_pub = now
                    if not announced:
                        print(f"已触发{source} {tag} 检测，等待感知结果。", flush=True)
                        announced = True
                elif not matched and not told_wait and now > started + 2.:
                    print(f"{source} 感知节点还没连上，继续等。", flush=True)
                    told_wait = True
                rclpy.spin_once(self, timeout_sec=0.02)
                if progress is not None:
                    progress()
                payload = self.latest.get(source)
                if payload is None or payload is previous or payload.get("mode") != tag:
                    continue
                if tag == "holes" and not require_pose:
                    return payload
                if tag == "holes":
                    return (hole_poses_from_result(payload), float(payload["stamp_sec"]),
                            payload.get("result_image"))
                return tag_pose_from_result(payload, tag)
            raise RuntimeError(f"90 秒内没有收到新的 {source} {tag} 感知结果")

    os.environ.setdefault(
        "FASTRTPS_DEFAULT_PROFILES_FILE",
        "/home/ubuntu/ganzhi/kexuedao_deploy_20261111/orin_kexuedao_offline_20261027/app/kexuedao/config/fastrtps_udp_only.xml")
    rclpy.init()
    node = Perception()
    interface = None
    hand = None
    gripper = None
    try:
        with directory:
            lower, upper = joint_limits(urdf)
        shift = np.round(hole_flange_cam[:3, 3] * 1000, 1)
        head_shift = np.round(head_base_cam[:3, 3] * 1000, 1)
        print(f"螺丝孔外参 {args.hole_eye}，{hole_eye_method}，法兰到相机平移 mm {shift.tolist()}。",
              flush=True)
        print(f"头部外参 {args.head_eye}，右臂基座下平移 mm {head_shift.tolist()}，"
              f"工位间 {float(head_spread.get('mm', 0)):.1f} mm / {float(head_spread.get('deg', 0)):.2f}°。",
              flush=True)
        print("感知节点需要已经运行。本程序会连接机器人，请先停止法兰发布和遥操作。", flush=True)
        node.wait_for_vision()
        interface = MarvinInterface(
            default_sdk_root(), args.robot_ip, lower, upper, enable_motion=False,
            control_rate_hz=args.control_rate_hz, speed_ratio=args.speed_ratio,
            speed_deg_s=args.speed_deg_s, acceleration_deg_s2=args.acceleration_deg_s2,
            max_tracking_error_deg=8., timeout_sec=1.)
        joints = interface.start()
        rows = np.asarray([sample["joints_deg"] for sample in samples])
        spread = float(np.max(rows.max(axis=0) - rows.min(axis=0))) if len(rows) else 0.
        print(f"示教 {len(samples)} 组，关节跨度最大 {spread:.1f}°。", flush=True)
        view_rows = load_view_joints(taught)
        targets = view_targets(joints, view_rows)
        view_travel = path_travel_deg(joints, targets)
        parts = coarse_segments()
        upper_approach = parts["upper_approach"]
        between_rows = parts["between"]
        coarse_return = parts["return"]
        upper_insert = parts["upper_insert"]
        lower_insert_joints = parts["lower_insert"]
        hole_seed = np.zeros(14)
        hole_seed[7:] = np.deg2rad(upper_approach[0])
        hole_preview = side_targets(hole_seed, upper_approach[1:], "right")
        hole_travel = path_travel_deg(hole_seed, hole_preview)
        drill_tip = np.array(DRILL_TIP_IN_FLANGE_M, dtype=float)
        raw_k = (eye.get("intrinsics") or {}).get("K")
        wrist_k = None if raw_k is None else np.asarray(raw_k, dtype=float)
        tag_flange = samples[-1]["T_tag_flange"]
        tip_mm = np.round(drill_tip * 1000., 1)
        print(f"钻头点在法兰下 {tip_mm.tolist()} mm。视觉只提供孔的位置，不用孔的姿态角。",
              flush=True)
        print(f"上下孔心沿结果图红色箭头正方向加 {HOLE_RED_SHIFT_M * 1000:.0f} mm，"
              f"上孔再沿红色箭头正方向加 {HOLE_UPPER_RED_EXTRA_M * 1000:.0f} mm，"
              f"下孔再沿红色箭头正方向加 {HOLE_LOWER_RED_EXTRA_M * 1000:.0f} mm，"
              f"沿绿色箭头反方向加 {abs(HOLE_GREEN_SHIFT_M) * 1000:.0f} mm。",
              flush=True)
        print(f"每个轨迹点的关节速度为设定值的 {TRAJECTORY_SPEED_SCALE:g} 倍，"
              f"即 {args.speed_deg_s * TRAJECTORY_SPEED_SCALE:.1f} °/s。",
              flush=True)
        print("第 3 点用头部相机区分上下孔，第 6 点给出孔心并和头部对比。",
              flush=True)
        print(f"第 {UPPER_APPROACH_INDEX + 1} 点之后，先到正对孔的示教关节。"
              "再用孔心把钻头平移对准，并沿当前钻头推进。"
              "侧向超过 15 mm 或轴向不在 2 到 25 mm 就停下。",
              flush=True)
        print(f"上孔看孔停在第 {UPPER_APPROACH_INDEX + 1} 点。"
              "上孔退回正对关节后，再走 2 个回退点，第 2 个点电钻再转 "
              f"{UPPER_RETREAT_SPIN_SEC:g} 秒。"
              "下孔退出后同样先到正对下孔的示教关节，再用下孔孔心塞入。"
              f"粗轨迹单段最大 {hole_travel:.1f}°。", flush=True)
        print(f"塞入后给出右臂相机图像。输入 TURN 才逆时针转电钻 {args.loosen_sec:g} 秒，"
              "输入 SKIP 不转并沿钻头退出。",
              flush=True)
        print(f"两颗拆完后走 {len(coarse_return)} 个点，最后一帧是 "
              + ", ".join(f"{value:.3f}" for value in parts["home"]) + "。", flush=True)
        print(f"观察轨迹 {len(targets)} 段，右臂单段最大 {view_travel:.1f}°。"
              "左臂保持不动。前 3 个观察点用一半时间。", flush=True)
        for index, row in enumerate(view_rows, 1):
            print(f"  {index}: {np.round(row, 1).tolist()}", flush=True)
        tray_rows = load_tray_joints(taught)
        tray_preview = side_targets(joints, tray_rows, "left")
        tray_travel = path_travel_deg(joints, tray_preview, slice(0, 7))
        print(f"托盘轨迹 {len(tray_rows)} 段，左臂单段最大 {tray_travel:.1f}°。"
              "右臂抓住电钻后才走，最后一个点闭合左夹爪。", flush=True)
        for index, row in enumerate(tray_rows, 1):
            print(f"  托盘{index}: {np.round(row, 1).tolist()}", flush=True)
        carry_rows = load_tray_carry_joints(taught)
        at_tray = np.array(joints, copy=True)
        at_tray[:7] = np.deg2rad(tray_rows[-1])
        carry_preview = side_targets(at_tray, carry_rows, "left")
        carry_travel = path_travel_deg(at_tray, carry_preview, slice(0, 7))
        print(f"托盘闭合后暂停 2 秒，再走搬运轨迹 {len(carry_rows)} 段，左臂单段最大 {carry_travel:.1f}°。"
              "夹爪保持闭合，右臂保持抓取姿势。", flush=True)
        for index, row in enumerate(carry_rows, 1):
            print(f"  搬运{index}: {np.round(row, 1).tolist()}", flush=True)
        print("右臂到第 3 点后，左臂以 15% 速度抓托盘接瓦片。"
              "右臂到达返回1后继续走，不转电钻。"
              f"左臂从到达该点起再停 {LEFT_RETRACT_DELAY_SEC:g} 秒才撤回。"
              "托盘放回后，左臂只到安装左1，后面的安装点已去掉，右臂保持不动。", flush=True)
        direction = "顺时针" if args.rs00_reverse else "逆时针"
        print(f"电钻用 {args.rs00_can} 节点 {args.rs00_node_id}，{args.rs00_torque_nm:g} N·m {direction}拆螺丝。"
              "先执行 bringup_can.sh can1 1000000。不要同时开 rs00_torque_node。", flush=True)
        print("输入 HOLE 后右臂才去停靠点。确认进槽之后电钻才转。", flush=True)
        if not args.execute:
            if hole_travel > 40.:
                print("螺丝孔单段超过 40°。确认路径安全后加 --allow-large-move --execute。", flush=True)
            else:
                print("只给出轨迹。加 --allow-large-move --execute 才会运动，不再输入 EXECUTE。", flush=True)
            return
        if hole_travel > 40. and not args.allow_large_move:
            raise RuntimeError("螺丝孔轨迹单段超过 40°。确认路径安全后加 --allow-large-move")
        from xrobotoolkit_teleop.hardware.interface.rs00_drill import Rs00Drill
        motor = Rs00Drill(
            args.rs00_can, args.rs00_node_id, args.rs00_torque_nm, telemetry=True)
        motor.forward = not args.rs00_reverse
        interface.submit(joints, np.zeros(14, dtype=bool))
        motor.open()
        hand = MountedRs00(motor)
        interface.submit(joints, np.zeros(14, dtype=bool))
        current = interface.begin_motion()
        if np.max(np.abs(current - joints)) > np.deg2rad(1.):
            raise RuntimeError("确认之前手臂已经移动，取消本次动作")
        period = 1. / args.control_rate_hz
        right_active = right_arm_mask()
        left_active = left_arm_mask()
        both_active = np.ones(14, dtype=bool)
        left_tray = LeftTrayMotion()

        def publish(target, mask):
            command = np.array(target, dtype=float, copy=True)
            active = np.array(mask, dtype=bool, copy=True)
            if left_tray.phase != "idle":
                command[:7] = np.deg2rad(left_tray.sample(time.monotonic()))
                active[:7] = True
                if gripper is not None and left_tray.closed:
                    gripper.command(255)
                elif gripper is not None and left_tray.released:
                    gripper.command(0)
                if left_tray.phase in ("run", "pause"):
                    interface.limiter.speed = max(
                        interface.limiter.speed, np.deg2rad(LEFT_SPEED_DEG_S))
            interface.submit(command, active)

        def service_hand(target, mask):
            def pulse():
                publish(target, mask)

            pulse()
            status = hand.status()
            if status["fault"]:
                status = hand.recover_finger_fault(status, progress=pulse)
            if status["fault"] and hand._close_blocked:
                raise RuntimeError("手指故障，闭合已停下。右臂仍保持")
            if not status["fault"]:
                hand.service(status)

        def hold(target, seconds, mask, close=False, grip=None):
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline:
                interface.feedback()
                publish(target, mask)
                if close:
                    service_hand(target, mask)
                if grip is not None:
                    grip.command(255)
                publish(target, mask)
                time.sleep(period)

        def move(name, target, mask, time_scale=1., minimum=None, speed_scale=1.):
            nonlocal current
            if not np.isfinite(time_scale) or not 0.5 <= time_scale <= 1.:
                raise ValueError("Time scale must be within [0.5, 1]")
            if not np.isfinite(speed_scale) or not 1. <= speed_scale <= 2.:
                raise ValueError("Speed scale must be within [1, 2]")
            if minimum is None:
                minimum = 2. * time_scale
            if not np.isfinite(minimum) or minimum <= 0:
                raise ValueError("Minimum move time must be positive")
            spans = []
            if np.any(mask[:7]):
                spans.append(slice(0, 7))
            if np.any(mask[7:]):
                spans.append(slice(7, 14))
            if not spans:
                raise RuntimeError("没有要动的关节")
            speed = min(20. * speed_scale,
                        args.speed_deg_s * TRAJECTORY_SPEED_SCALE * speed_scale / time_scale)
            acceleration = args.acceleration_deg_s2 / time_scale ** 2
            duration = segment_duration(current, target, speed, acceleration, minimum)
            limiter = interface.limiter
            saved_speed, saved_acceleration = limiter.speed, limiter.acceleration
            limiter.speed = np.deg2rad(speed)
            limiter.acceleration = np.deg2rad(acceleration)
            print(f"移动到{name}，约 {duration:.1f} s", flush=True)
            begin = time.monotonic()
            settled = None
            try:
                while True:
                    now = time.monotonic()
                    publish(interpolate(current, target, (now - begin) / duration), mask)
                    feedback = interface.feedback()
                    arm_error = max(
                        float(np.max(np.abs(feedback[span] - target[span]))) for span in spans)
                    if now - begin >= duration and arm_error <= np.deg2rad(0.5):
                        settled = now if settled is None else settled
                        if now - settled >= 0.5:
                            current = feedback
                            return
                    else:
                        settled = None
                    if now - begin > duration + 10.:
                        raise RuntimeError(f"未能在时限内到达{name}")
                    time.sleep(max(0., period - (time.monotonic() - now)))
            finally:
                limiter.speed, limiter.acceleration = saved_speed, saved_acceleration

        def wait_line(prompt, accepted, target, mask, grip=None):
            print(prompt, flush=True)
            while True:
                interface.feedback()
                publish(target, mask)
                service_hand(target, mask)
                if grip is not None:
                    grip.command(255)
                publish(target, mask)
                ready, _, _ = select.select([sys.stdin], [], [], period)
                if not ready:
                    continue
                line = sys.stdin.readline().strip()
                if line in accepted:
                    return line
                print(f"请输入 {' 或 '.join(sorted(accepted))}。", flush=True)

        print("电钻已在右臂法兰上，跳过抓取。电机保持关闭，到位后才转。", flush=True)
        from xrobotoolkit_teleop.hardware.interface.rgd_serial import RgdSerial
        gripper = RgdSerial(
            args.left_rgd_port, force=args.left_rgd_force, speed=args.left_rgd_speed,
            rotate_force=95, rotate_speed=50)

        def pump():
            publish(current, both_active)
            interface.feedback()

        print("准备左夹爪。手指保持张开，到托盘第 6 点才闭合。", flush=True)
        gripper.activate(progress=pump)
        gripper.command(0)

        def set_left_ratio(robot, _dcss):
            robot.set_vel_acc(arm="A", velRatio=LEFT_SPEED_RATIO, AccRatio=LEFT_SPEED_RATIO)

        interface.exclusive(set_left_ratio)
        current = interface.feedback()
        #
        # def pump():
        #     interface.submit(current, both_active)
        #     interface.feedback()
        #
        # print("准备左夹爪。若它尚未初始化，手指会先回到张开零位；到托盘最后一点才闭合。", flush=True)
        # pump()
        # gripper.activate(progress=pump)
        # pump()
        # gripper.command(0)
        # hold(current, 2., both_active)
        # 恢复双臂时取消下面整段注释：左臂抓托盘、停 2 秒、再搬运。
        # tray_targets = side_targets(current, tray_rows, "left")
        # live_tray_travel = path_travel_deg(current, tray_targets, slice(0, 7))
        # if live_tray_travel > 40. and not args.allow_large_move:
        #     print(f"托盘轨迹单段 {live_tray_travel:.1f}°。确认后加 --allow-large-move。", flush=True)
        #     wait_line("输入 RELEASE 结束。", {"RELEASE"}, current, both_active)
        #     return
        # print(f"左臂去托盘，单段最大 {live_tray_travel:.1f}°。右臂保持抓电钻的姿势。", flush=True)
        # try:
        #     for index, target in enumerate(tray_targets, 1):
        #         gripper.command(0)
        #         move(f"托盘位{index}", target, left_active)
        #         if index < len(tray_targets):
        #             gripper.command(0)
        #         else:
        #             gripper.command(255)
        #             print("已到托盘上方，闭合左夹爪。", flush=True)
        # except RuntimeError as exc:
        #     print(f"{exc}。停在当前位置。托住双臂后输入 RELEASE。", flush=True)
        #     wait_line("输入 RELEASE 结束。", {"RELEASE"}, current, both_active)
        #     return
        # print("暂停 2 秒后搬运。", flush=True)
        # gripper.command(255)
        # hold(current, 2., left_active, grip=gripper)
        # carry_targets = side_targets(current, carry_rows, "left")
        # live_carry_travel = path_travel_deg(current, carry_targets, slice(0, 7))
        # if live_carry_travel > 40. and not args.allow_large_move:
        #     raise RuntimeError("搬运轨迹单段超过 40°。确认路径安全后加 --allow-large-move")
        # print(f"左夹爪保持闭合，继续搬运，单段最大 {live_carry_travel:.1f}°。", flush=True)
        # gripper.command(255)
        # for index, target in enumerate(carry_targets, 1):
        #     move(f"搬运位{index}", target, left_active)
        #     gripper.command(255)
        # closed = gripper.status()
        # print(f"左夹爪位置 {closed['position']}（0 为闭合），grip_state={closed['grip_state']}。命令保持闭合。",
        #       flush=True)
        answer = wait_line(
            "电钻已在法兰上。输入 HOLE，右臂才去螺丝孔。输入 RELEASE 结束。",
            {"HOLE", "RELEASE"}, current, right_active)
        if answer != "HOLE":
            print("未去螺丝孔。左夹爪保持闭合。托住双臂后再结束。", flush=True)
            return
        print("左臂先不动。右臂到第 3 点后，左臂才去抓托盘。", flush=True)

        def spin_at_return(index):
            spin = "顺时针" if args.rs00_reverse else "逆时针"
            print(f"返回{index}，电钻{spin}，转 {RETURN_SPIN_SEC:g} 秒。", flush=True)
            hand.drill.forward = not args.rs00_reverse
            hand.set_drill_pressed(False)
            hand.set_drill_pressed(True)
            if not hand._drill_pressed:
                print("电钻没有转起来。停在当前位置。", flush=True)
                return False
            hold(current, RETURN_SPIN_SEC, right_active)
            hand.set_drill_pressed(False)
            hand.set_drill_pressed(True)
            print(f"返回{index}电钻已关。右臂继续往下走。", flush=True)
            return True

        def play_rows(rows, label, first_index=1):
            targets = side_targets(current, rows, "right")
            travel = path_travel_deg(current, targets)
            if travel > 40. and not args.allow_large_move:
                print(f"{label}单段 {travel:.1f}°。确认后加 --allow-large-move。", flush=True)
                wait_line("输入 RELEASE 结束。", {"RELEASE"}, current, right_active)
                return False
            if first_index == 1:
                spin_note = "返回1不转电钻。"
            else:
                spin_note = f"返回{first_index}电钻转 {RETURN_SPIN_SEC:g} 秒。"
            if left_tray.phase == "idle":
                left_note = f"左臂保持不动。{spin_note}"
            else:
                left_note = (
                    f"{spin_note}右臂随后继续走。"
                    f"左臂再停 {LEFT_RETRACT_DELAY_SEC:g} 秒才撤回。")
            print(f"{label}，单段最大 {travel:.1f}°。{left_note}", flush=True)
            try:
                for index, target in enumerate(targets, first_index):
                    move(f"{label}{index}", target, right_active, minimum=0.8)
                    if label == "返回" and index == first_index:
                        if left_tray.phase not in ("idle", "done"):
                            print(f"右臂已到返回{index}。左臂再停 "
                                  f"{LEFT_RETRACT_DELAY_SEC:g} 秒。", flush=True)
                            left_tray.request_retract(time.monotonic(), index)
                        if index != 1 and not spin_at_return(index):
                            return False
            except RuntimeError as exc:
                print(f"{exc}。停在当前位置。", flush=True)
                wait_line("输入 RELEASE 结束。", {"RELEASE"}, current, right_active)
                return False
            return True

        def settle_gripper(rotation, opening):
            """Hold both arms until the left gripper reaches the taught angle and opening."""
            timeout = 8.
            if rotation is not None:
                status = gripper.status()
                timeout = max(timeout, abs(float(status["rotation_deg"]) - float(rotation)) / 30. + 4.)
            deadline = time.monotonic() + timeout
            while True:
                publish(np.array(current, copy=True), both_active)
                status = gripper.status()
                rotation_ready = rotation is None or abs(status["rotation_deg"] - rotation) <= 8.
                opening_ready = opening is None or abs(status["position"] - opening) <= 20
                if rotation_ready and opening_ready:
                    return True
                if time.monotonic() >= deadline:
                    print(f"夹爪未到位：转角 {status['rotation_deg']}°，开合 {status['position']}。"
                          "停在当前位置。", flush=True)
                    return False
                time.sleep(period)

        def command_install_grip(spec, grip_state):
            if spec is None:
                return True
            rotation, opening = spec
            sent_rotation = rotation != grip_state["rotation"]
            sent_opening = opening != grip_state["opening"]
            if sent_rotation:
                print(f"左夹爪转到 {rotation}°。", flush=True)
                gripper.set_absolute_rotation(int(rotation))
                grip_state["rotation"] = rotation
            if sent_opening:
                print(f"左夹爪开合到 {opening}。", flush=True)
                gripper.set_opening(int(opening))
                grip_state["opening"] = opening
            if not sent_rotation and not sent_opening:
                return True
            return settle_gripper(
                rotation if sent_rotation else None,
                opening if sent_opening else None)

        def install_new_tile():
            """Pick up the next tile from the pose where the tray was put down."""
            nonlocal current
            paired = max(0, len(LEFT_INSTALL_DEG) - LEFT_INSTALL_RIGHT_INDEX + 1)
            if (len(LEFT_INSTALL_DEG) != len(LEFT_INSTALL_GRIP)
                    or len(RIGHT_INSTALL_DEG) != paired):
                raise RuntimeError("安装轨迹点数不一致")
            print("等左臂放回托盘，再去取新瓦片。", flush=True)
            while left_tray.phase != "done":
                publish(np.array(current, copy=True), right_active)
                current = interface.feedback()
                time.sleep(period)
            current = interface.feedback()
            left_tray.phase = "idle"
            left_targets = side_targets(current, LEFT_INSTALL_DEG, "left")
            right_targets = side_targets(current, RIGHT_INSTALL_DEG, "right")
            left_travel = path_travel_deg(current, left_targets, slice(0, 7))
            right_travel = (0. if not right_targets
                            else path_travel_deg(current, right_targets, slice(7, 14)))
            if max(left_travel, right_travel) > 40. and not args.allow_large_move:
                print(f"安装单段左臂 {left_travel:.1f}°，右臂 {right_travel:.1f}°。"
                      "确认后加 --allow-large-move。", flush=True)
                wait_line("输入 RELEASE 结束。", {"RELEASE"}, current, both_active)
                return False

            def set_install_ratio(robot, _dcss):
                robot.set_vel_acc(arm="A", velRatio=LEFT_SPEED_RATIO, AccRatio=LEFT_SPEED_RATIO)
                robot.set_vel_acc(arm="B", velRatio=LEFT_SPEED_RATIO, AccRatio=LEFT_SPEED_RATIO)

            interface.exclusive(set_install_ratio)
            current = interface.feedback()
            print(f"托盘已放回。左臂去取新瓦片，只到安装左1，共 {len(LEFT_INSTALL_DEG)} 个点。"
                  "右臂保持不动，左臂按 15% 走。",
                  flush=True)
            grip_state = {"rotation": None, "opening": 1000}
            try:
                for index, left_row in enumerate(LEFT_INSTALL_DEG, 1):
                    target = np.array(current, copy=True)
                    target[:7] = np.deg2rad(left_row)
                    if index <= LEFT_INSTALL_RIGHT_INDEX:
                        move(f"安装左{index}", target, left_active, minimum=0.8)
                    else:
                        right_row = RIGHT_INSTALL_DEG[index - LEFT_INSTALL_RIGHT_INDEX]
                        target[7:14] = np.deg2rad(right_row)
                        step = float(np.rad2deg(np.max(np.abs(target - current))))
                        if step >= 0.05:
                            move(f"安装{index}", target, both_active, minimum=0.8)
                    if not command_install_grip(LEFT_INSTALL_GRIP[index - 1], grip_state):
                        wait_line("输入 RELEASE 结束。", {"RELEASE"}, current, both_active)
                        return False
                    if index == LEFT_INSTALL_RIGHT_INDEX:
                        target = np.array(current, copy=True)
                        target[7:14] = np.deg2rad(RIGHT_INSTALL_DEG[0])
                        print(f"左臂已到安装第 {LEFT_INSTALL_RIGHT_INDEX} 点，右臂开始配合。", flush=True)
                        move("安装右1", target, right_active, minimum=0.8)
            except RuntimeError as exc:
                print(f"{exc}。停在当前位置。", flush=True)
                wait_line("输入 RELEASE 结束。", {"RELEASE"}, current, both_active)
                return False
            print("左臂已到安装左1。", flush=True)
            return True

        def tracking_error_deg(target):
            feedback = interface.feedback()
            return float(np.rad2deg(np.max(np.abs(feedback[7:14] - target[7:14]))))

        def nudge(name, joints_deg, baseline):
            """Move one small step. On a tracking jump, command the pose held before this step."""
            nonlocal current
            target = np.array(current, copy=True)
            target[:7] = np.deg2rad(LEFT_HOLD_DEG)
            target[7:14] = np.deg2rad(np.asarray(joints_deg, dtype=float))
            speed = 5.
            duration = segment_duration(current, target, speed, 20., 0.4)
            limiter = interface.limiter
            saved_speed, saved_acceleration = limiter.speed, limiter.acceleration
            limiter.speed = np.deg2rad(speed)
            limiter.acceleration = np.deg2rad(20.)
            begin = time.monotonic()
            settled = None
            previous = np.array(current, copy=True)
            try:
                while True:
                    now = time.monotonic()
                    elapsed = now - begin
                    interface.submit(interpolate(previous, target, min(1., elapsed / duration)), right_active)
                    error = tracking_error_deg(target)
                    if elapsed >= duration and error <= 0.5:
                        settled = now if settled is None else settled
                        if now - settled >= 0.2:
                            current = interface.feedback()
                            return "ok"
                    else:
                        settled = None
                    if elapsed >= duration and contact_seen(error, baseline):
                        interface.submit(previous, right_active)
                        current = interface.feedback()
                        print(f"{name}跟踪误差 {error:.2f}°，钻头停在瓦面上。", flush=True)
                        return "contact"
                    if elapsed > duration + 1.:
                        interface.submit(previous, right_active)
                        current = interface.feedback()
                        print(f"{name}没有到位，跟踪误差 {error:.2f}°。", flush=True)
                        return "contact"
                    time.sleep(period)
            finally:
                limiter.speed, limiter.acceleration = saved_speed, saved_acceleration

        def look(source, point):
            def pulse():
                publish(np.array(current, copy=True), right_active)
                interface.feedback()

            label = "头部" if source == "head" else "右臂"
            print(f"第 {point} 点触发{label}相机 holes。", flush=True)
            return node.detect("holes", pulse, source)

        def ensure_planner(robot):
            if getattr(interface, "planner_ready", False):
                return
            cfg = default_sdk_root() / "CommonConfig/M6S-Lite-CCS-615-AB-NN.MvKDCfg"
            if not robot.pln_init(str(cfg)):
                raise RuntimeError(f"规划限位初始化失败：{cfg}")
            interface.planner_ready = True

        def wait_traj(timeout, watch_contact, target_deg):
            target = [float(value) for value in target_deg]
            deadline = time.monotonic() + timeout
            started = time.monotonic()
            saw = False
            baseline = None
            while time.monotonic() < deadline:
                data, _feedback = interface._read(starting=True)
                output = data["outputs"][1]
                code = traj_code(output["traj_state"])
                gap = max(abs(left - right) for left, right in zip(output["fb_joint_pos"], target))
                error = max(abs(left - right) for left, right in zip(output["fb_joint_pos"], output["fb_joint_cmd"]))
                if code != 0:
                    saw = True
                if watch_contact:
                    if baseline is None:
                        baseline = error
                    elif contact_seen(error, baseline):
                        interface.robot.stopRunPln_joint("B")
                        print(f"跟踪误差 {error:.2f}°，直线已停下。不转电钻。", flush=True)
                        return "contact"
                if code == 0 and gap < 0.5 and (saw or time.monotonic() - started > 0.4):
                    return "ok"
                time.sleep(0.05)
            interface.robot.stopRunPln_joint("B")
            return "timeout"

        def run_joint_plan(target_deg, timeout=60.):
            start = [float(value) for value in np.rad2deg(interface.feedback()[7:14])]
            goal = [float(value) for value in target_deg]

            def action(robot, _dcss):
                ensure_planner(robot)
                sent = robot.setPln_joint("B", start, goal, PLAN_RATIO, PLAN_RATIO)
                if not sent:
                    return "send_failed"
                return wait_traj(timeout, False, goal)

            return interface.exclusive(action)

        def run_line(start_flange, end_flange, timeout=30., watch_contact=False):
            reference = [float(value) for value in np.rad2deg(interface.feedback()[7:14])]

            def action(robot, _dcss):
                ensure_planner(robot)
                try:
                    points, point_set = kine.movLA(
                        flange_xyzabc(kine, start_flange), flange_xyzabc(kine, end_flange),
                        reference, INSERT_VEL_MM_S, INSERT_ACC_MM_S2, 50)
                except (RuntimeError, ValueError) as exc:
                    print(f"直线规划失败：{exc}", flush=True)
                    return "plan_failed"
                if point_set is None or not points:
                    return "plan_failed"
                try:
                    if not joints_within_j6(points, J6_LIMIT_DEG):
                        print(f"直线会让第6关节超出 ±{J6_LIMIT_DEG:.0f}°。", flush=True)
                        return "j6"
                    try:
                        sent = robot.setPln_Cart("B", point_set)
                    except RuntimeError as exc:
                        print(f"直线没有下发：{exc}", flush=True)
                        return "send_failed"
                    if not sent:
                        return "send_failed"
                    return wait_traj(timeout, watch_contact, points[-1])
                finally:
                    kine.destroy_point_set(point_set)

            return interface.exclusive(action)

        def enter_hole(hole_name, hole_pose, camera_axis, pose_from):
            nonlocal current
            del camera_axis  # The hole normal is not the feed direction.
            approach = flange_tools.flange_pose(kine, np.rad2deg(current[7:14]))
            reference = np.asarray(hole_pose, dtype=float)[:3, 3].copy()
            where = np.round(reference * 1000., 1)
            print(f"{hole_name}孔的位置来自{pose_from}，基座 mm {where.tolist()}。"
                  "保持当前钻头方向，先平移对准，再沿钻头推进。",
                  flush=True)

            def current_flange():
                return flange_tools.flange_pose(kine, np.rad2deg(current[7:14]))

            def hold_pulse():
                interface.submit(np.array(current, copy=True), right_active)
                interface.feedback()

            def look_hole():
                try:
                    payload = node.detect("holes", hold_pulse, "wrist", require_pose=False)
                except RuntimeError as exc:
                    print(f"{hole_name}右臂相机没有结果：{exc}。沿用{pose_from}的位置。", flush=True)
                    return None
                if payload.get("ok"):
                    try:
                        seen = hole_poses_from_result(payload)
                    except RuntimeError as exc:
                        print(f"{hole_name}右臂位姿不可用：{exc}", flush=True)
                        seen = []
                    found = holes_in_base(current_flange(), hole_flange_cam, seen)
                    picked = nearest_base_hole(found, reference)
                    if picked is not None:
                        pixel = picked["hole"].get("pixel_xy")
                        if pixel:
                            pixel_text = f"像素 {float(pixel[0]):.0f}, {float(pixel[1]):.0f}"
                        else:
                            pixel_text = "无像素"
                        print(f"{hole_name}腕部孔 {picked['hole'].get('id', '')}，{pixel_text}，"
                              f"离上次目标 {picked['distance_m'] * 1000:.1f} mm。", flush=True)
                        return np.asarray(picked["point"], dtype=float)
                pixels = hole_pixels_from_payload(payload)
                hit = None
                if pixels and wrist_k is not None:
                    hit = hole_from_pixels(
                        current_flange(), hole_flange_cam, wrist_k, pixels,
                        np.asarray(hole_pose, dtype=float)[:3, 3],
                        np.asarray(hole_pose, dtype=float)[:3, 2], reference)
                if hit is not None:
                    pixel = hit["pixel_xy"]
                    gap = float(np.linalg.norm(hit["point"] - reference))
                    print(f"{hole_name}瓦片位姿没有通过，改用孔像素 "
                          f"{pixel[0]:.0f}, {pixel[1]:.0f}，离上次目标 {gap * 1000:.1f} mm。",
                          flush=True)
                    return hit["point"]
                print(f"{hole_name}右臂相机没有可用的孔：{payload.get('error') or '无像素'}。"
                      f"沿用{pose_from}的位置，不再重复检测。", flush=True)
                return None

            def move_flange(name, goal, watch_contact):
                nonlocal current
                start = current_flange()
                seed = np.rad2deg(current[7:14])
                solved = solve_guarded_flange(kine, ik_type, goal, seed, J6_LIMIT_DEG)
                if solved is None:
                    print(f"{name}逆解失败：{ik_limit_text(kine, ik_type, goal, seed)}。"
                          "停在当前位置，不转电钻。", flush=True)
                    return False
                status = run_line(start, goal, timeout=20., watch_contact=watch_contact)
                current = interface.feedback()
                if status in ("ok", "contact", "j6"):
                    return status
                print(f"{name}没有完成（{status}）。停在当前位置。", flush=True)
                return False

            def feed_toward(name, point):
                flange = current_flange()
                _lateral, ahead, direction = hole_axis_miss(flange, drill_tip, point)
                if ahead <= 0.:
                    print(f"{name}钻头已经到孔的深度。", flush=True)
                    return "seated"
                travel = min(MAX_FEED_M, ahead + SEAT_PAST_M)
                print(f"{name}沿钻头还差 {ahead * 1000:.1f} mm，"
                      f"按每段 {FEED_CHUNK_M * 1000:.0f} mm、{INSERT_VEL_MM_S:.0f} mm/s 推进"
                      f"{travel * 1000:.1f} mm。", flush=True)
                covered = 0.
                while covered + 1e-6 < travel:
                    flange = current_flange()
                    _lateral, ahead_now, direction = hole_axis_miss(flange, drill_tip, point)
                    if ahead_now <= 0.:
                        return "seated"
                    step = min(FEED_CHUNK_M, travel - covered, ahead_now + SEAT_PAST_M)
                    if step < 1e-4:
                        return "seated"
                    status = move_flange(name, backup_flange(flange, direction, -step), True)
                    if status is False:
                        return False
                    if status == "j6":
                        print(f"{name}再往前会顶到第 6 关节限位。停在当前位置，不转电钻。",
                              flush=True)
                        return False
                    covered += step
                    if status == "contact":
                        _lateral, still, _direction = hole_axis_miss(
                            current_flange(), drill_tip, point)
                        print(f"{name}顶到了，沿钻头还差 {still * 1000:.1f} mm。", flush=True)
                        if still <= FACE_MISS_M:
                            return "seated"
                        return "face"
                    if status != "ok":
                        return False
                _lateral, still, _direction = hole_axis_miss(current_flange(), drill_tip, point)
                if still > FACE_MISS_M:
                    print(f"{name}进了 {covered * 1000:.1f} mm，离孔还有 {still * 1000:.1f} mm。"
                          "不再往前。", flush=True)
                    return False
                return "seated"

            seen = look_hole()
            point = reference if seen is None else seen
            chunk = ALIGN_CHUNK_M
            aimed = None
            for index in range(1, 31):
                flange = current_flange()
                lateral, ahead, _direction = hole_axis_miss(flange, drill_tip, point)
                miss = float(np.linalg.norm(lateral))
                print(f"{hole_name}第 {index} 次对准，侧向 {miss * 1000:.1f} mm，"
                      f"沿钻头还差 {ahead * 1000:.1f} mm。", flush=True)
                if miss <= ALIGN_TOL_M:
                    aimed = point
                    break
                status = move_flange(
                    f"{hole_name}对准{index}",
                    shift_flange(flange, clamp_translation(lateral, chunk)), True)
                if status == "j6":
                    if chunk <= ALIGN_STEP_M + 1e-9:
                        print(f"{hole_name}对准会顶到第 6 关节限位。停在当前位置，不转电钻。",
                              flush=True)
                        return False
                    chunk = ALIGN_STEP_M
                    print(f"{hole_name}这一段太大，改成每次 {ALIGN_STEP_M * 1000:.0f} mm。"
                          "不再看相机。", flush=True)
                    continue
                if status is False:
                    return False
                if status == "contact":
                    print(f"{hole_name}对准时顶到瓦面，退 {HIT_RETRACT_M * 1000:.0f} mm。",
                          flush=True)
                    flange = current_flange()
                    _lateral, _ahead, direction = hole_axis_miss(flange, drill_tip, point)
                    back = move_flange(
                        f"{hole_name}对准退回", backup_flange(flange, direction, HIT_RETRACT_M), False)
                    if back is False or back == "j6":
                        return False
                    aimed = point
                    break
            else:
                flange = current_flange()
                lateral, _ahead, _direction = hole_axis_miss(flange, drill_tip, point)
                miss = float(np.linalg.norm(lateral))
                if miss > FACE_MISS_M:
                    print(f"{hole_name}侧向还剩 {miss * 1000:.1f} mm，不再塞入。", flush=True)
                    return False
                aimed = point

            result = feed_toward(f"{hole_name}推进", aimed)
            if result is False:
                return False
            if result == "face":
                flange = current_flange()
                _lateral, _ahead, direction = hole_axis_miss(flange, drill_tip, aimed)
                home = backup_flange(flange, direction, HIT_RETRACT_M)
                print(f"{hole_name}退 {HIT_RETRACT_M * 1000:.0f} mm，"
                      f"再在瓦面上试 {SPIRAL_RADIUS_M * 1000:.0f} mm 的螺旋。", flush=True)
                back = move_flange(f"{hole_name}退回", home, False)
                if back is False or back == "j6":
                    return False
                home = current_flange()
                seated = False
                for index, (along_u, along_v) in enumerate(spiral_ring(), 1):
                    _point, direction = tip_on_axis(home, drill_tip)
                    status = move_flange(
                        f"{hole_name}螺旋{index}",
                        translate_in_plane(home, direction, along_u, along_v), False)
                    if status is False or status == "j6":
                        return False
                    result = feed_toward(f"{hole_name}螺旋{index}", aimed)
                    if result is False:
                        return False
                    if result == "seated":
                        seated = True
                        break
                    back = move_flange(f"{hole_name}螺旋退回{index}", home, False)
                    if back is False or back == "j6":
                        return False
                if not seated:
                    print(f"{hole_name}螺旋后仍顶在瓦面上。停在当前位置，不转电钻。", flush=True)
                    return False
            print(f"{hole_name}钻头已沿当前方向送到孔深。先看右臂相机，再决定是否转电钻。",
                  flush=True)
            start = approach

            def pulse():
                interface.submit(np.array(current, copy=True), right_active)
                interface.feedback()

            try:
                _seen, _stamp, raw_image = node.detect("holes", pulse, "wrist")
            except RuntimeError as exc:
                raw_image = None
                print(f"右臂相机没有结果：{exc}", flush=True)
            source = host_result_image(raw_image)
            if source is None:
                print("右臂相机没有给出图像。", flush=True)
            else:
                seat_image = Path(f"/tmp/grasp_drill_seat_{hole_name}.jpg")
                seat_image.write_bytes(source.read_bytes())
                print(f"右臂图像：{seat_image}", flush=True)
                show_choice_image(seat_image)
            answer = wait_line(
                "输入 TURN 转动电钻，输入 SKIP 不转并沿钻头退出，或输入 RELEASE 停在这里。",
                {"TURN", "SKIP", "RELEASE"}, current, right_active)
            if answer == "RELEASE":
                print(f"{hole_name}停在塞入位置，电钻不转。", flush=True)
                return "stop"
            if answer == "TURN":
                spin = "顺时针" if args.rs00_reverse else "逆时针"
                print(f"{hole_name}电钻{spin}，转 {args.loosen_sec:g} 秒。", flush=True)
                hand.drill.forward = not args.rs00_reverse
                hand.set_drill_pressed(False)
                hand.set_drill_pressed(True)
                if not hand._drill_pressed:
                    print("电钻没有转起来。", flush=True)
                    return False
                hold(current, args.loosen_sec, right_active)
            else:
                print(f"{hole_name}不转电钻，沿钻头退出。", flush=True)
            back = flange_tools.flange_pose(kine, np.rad2deg(current[7:14]))
            status = run_line(back, start, timeout=30., watch_contact=False)
            current = interface.feedback()
            if answer == "TURN":
                hand.set_drill_pressed(False)
                hand.set_drill_pressed(True)
                print(f"{hole_name}电钻已关。退出直线结果：{status}。", flush=True)
            else:
                print(f"{hole_name}退出直线结果：{status}。", flush=True)
            return status == "ok"

        def seat_taught(hole_name, standoff_deg, hole_point, pose_from,
                        retreat_rows=None, spin_after=None):
            """Face the hole with the taught joints, then seat on the visual position.

            retreat_rows replaces the usual return to the facing joints. spin_after
            is the 1-based retreat point where the drill runs for 2 seconds.
            """
            nonlocal current
            where = np.round(np.asarray(hole_point, dtype=float).reshape(3) * 1000., 1)
            print(f"{hole_name}孔的位置来自{pose_from}，基座 mm {where.tolist()}。"
                  "先到正对孔的示教关节，再只用孔心对准和推进，不用孔的姿态角。",
                  flush=True)
            if abs(float(standoff_deg[5])) > J6_LIMIT_DEG + 0.05:
                print(f"{hole_name}示教第6关节 {float(standoff_deg[5]):.1f}°，"
                      f"超过 ±{J6_LIMIT_DEG:.0f}°。停在当前位置。", flush=True)
                return False
            try:
                target = side_targets(current, [standoff_deg], "right")[0]
                travel = path_travel_deg(current, [target])
                if travel > 40. and not args.allow_large_move:
                    print(f"{hole_name}靠近孔单段 {travel:.1f}°。确认后加 --allow-large-move。",
                          flush=True)
                    wait_line("输入 RELEASE 结束。", {"RELEASE"}, current, right_active)
                    return False
                move(f"{hole_name}孔正对", target, right_active, minimum=0.8)
            except RuntimeError as exc:
                print(f"{exc}。停在当前位置。", flush=True)
                wait_line("输入 RELEASE 结束。", {"RELEASE"}, current, right_active)
                return False
            flange = flange_tools.flange_pose(kine, np.rad2deg(current[7:14]))
            planned = seat_from_hole(flange, drill_tip, hole_point)
            lateral, ahead, _direction = hole_axis_miss(flange, drill_tip, hole_point)
            print(f"{hole_name}孔相对钻头 侧向 {np.linalg.norm(lateral) * 1000:.1f} mm，"
                  f"沿钻头 {ahead * 1000:.1f} mm。", flush=True)
            if planned is None:
                print(f"{hole_name}这个偏差不能当作小修正。停在正对孔的关节，不塞入。",
                      flush=True)
                return False
            # One move. An intermediate slide keeps joint 6 near 58°, which
            # shrinks joint 7 to about ±29°. The facing pose is already at
            # about -35° there, so that slide is rejected. The full insertion
            # lowers joint 6 and joint 7 fits.
            goals = [(f"{hole_name}孔塞入", planned["seated"])]
            try:
                for name, goal in goals:
                    seed = np.rad2deg(current[7:14])
                    solved = solve_seated_flange(kine, ik_type, goal, seed, J6_LIMIT_DEG)
                    if solved is None:
                        print(f"{name}逆解失败：{ik_limit_text(kine, ik_type, goal, seed)}。"
                              "停在当前位置，不转电钻。", flush=True)
                        return False
                    target = side_targets(current, [solved], "right")[0]
                    move(name, target, right_active, minimum=0.8)
            except RuntimeError as exc:
                print(f"{exc}。停在当前位置。", flush=True)
                wait_line("输入 RELEASE 结束。", {"RELEASE"}, current, right_active)
                return False

            def pulse():
                publish(np.array(current, copy=True), right_active)
                interface.feedback()

            try:
                _seen, _stamp, raw_image = node.detect("holes", pulse, "wrist")
            except RuntimeError as exc:
                raw_image = None
                print(f"右臂相机没有结果：{exc}", flush=True)
            source = host_result_image(raw_image)
            if source is None:
                print("右臂相机没有给出图像。", flush=True)
            else:
                seat_image = Path(f"/tmp/grasp_drill_seat_{hole_name}.jpg")
                seat_image.write_bytes(source.read_bytes())
                print(f"右臂图像：{seat_image}", flush=True)
                show_choice_image(seat_image)
            answer = wait_line(
                "输入 TURN 转动电钻，输入 SKIP 不转并退回还差 10 mm 的关节，或输入 RELEASE 停在这里。",
                {"TURN", "SKIP", "RELEASE"}, current, right_active)
            if answer == "RELEASE":
                print(f"{hole_name}停在塞入位置，电钻不转。", flush=True)
                return "stop"
            if answer == "TURN":
                spin = "顺时针" if args.rs00_reverse else "逆时针"
                print(f"{hole_name}电钻{spin}，转 {args.loosen_sec:g} 秒。", flush=True)
                hand.drill.forward = not args.rs00_reverse
                hand.set_drill_pressed(False)
                hand.set_drill_pressed(True)
                if not hand._drill_pressed:
                    print("电钻没有转起来。", flush=True)
                    return False
                hold(current, args.loosen_sec, right_active)
            else:
                print(f"{hole_name}不转电钻，退回还差 10 mm 的关节。", flush=True)

            def spin_here(where, seconds):
                spin = "顺时针" if args.rs00_reverse else "逆时针"
                print(f"{where}，电钻{spin}，转 {seconds:g} 秒。", flush=True)
                hand.drill.forward = not args.rs00_reverse
                hand.set_drill_pressed(False)
                hand.set_drill_pressed(True)
                if not hand._drill_pressed:
                    print("电钻没有转起来。停在当前位置。", flush=True)
                    return False
                hold(current, seconds, right_active)
                hand.set_drill_pressed(False)
                hand.set_drill_pressed(True)
                print(f"{where}电钻已关。", flush=True)
                return True

            if retreat_rows is not None:
                if answer == "TURN":
                    hand.set_drill_pressed(False)
                    hand.set_drill_pressed(True)
                    print(f"{hole_name}电钻已关。", flush=True)
                sequence = [np.asarray(row, dtype=float) for row in retreat_rows]
                targets = side_targets(current, sequence, "right")
                travel = path_travel_deg(current, targets)
                if travel > 40. and not args.allow_large_move:
                    print(f"{hole_name}孔回退单段 {travel:.1f}°。确认后加 --allow-large-move。",
                          flush=True)
                    wait_line("输入 RELEASE 结束。", {"RELEASE"}, current, right_active)
                    return False
                try:
                    for index, target in enumerate(targets, 1):
                        move(f"{hole_name}孔回退{index}", target, right_active, minimum=0.8)
                        if spin_after is not None and index == int(spin_after):
                            if not spin_here(f"到达{hole_name}孔回退{index}", UPPER_RETREAT_SPIN_SEC):
                                return False
                except RuntimeError as exc:
                    print(f"{exc}。停在当前位置。", flush=True)
                    wait_line("输入 RELEASE 结束。", {"RELEASE"}, current, right_active)
                    return False
                return True
            try:
                back = side_targets(current, [standoff_deg], "right")[0]
                move(f"{hole_name}孔退出", back, right_active, minimum=0.8)
            except RuntimeError as exc:
                print(f"{exc}。停在当前位置。", flush=True)
                if answer == "TURN":
                    hand.set_drill_pressed(False)
                return False
            if answer == "TURN":
                hand.set_drill_pressed(False)
                hand.set_drill_pressed(True)
                print(f"{hole_name}电钻已关。", flush=True)
            if hole_name == "上":
                extra = side_targets(current, UPPER_RETREAT_DEG, "right")
                travel = path_travel_deg(current, extra)
                if travel > 40. and not args.allow_large_move:
                    print(f"上孔回退单段 {travel:.1f}°。确认后加 --allow-large-move。", flush=True)
                    wait_line("输入 RELEASE 结束。", {"RELEASE"}, current, right_active)
                    return False
                try:
                    for index, target in enumerate(extra, 2):
                        move(f"上孔回退{index}", target, right_active, minimum=0.8)
                except RuntimeError as exc:
                    print(f"{exc}。停在当前位置。", flush=True)
                    wait_line("输入 RELEASE 结束。", {"RELEASE"}, current, right_active)
                    return False
                if not spin_here("到达上孔回退的第 2 个新增点", UPPER_RETREAT_SPIN_SEC):
                    return False
            return True

        head_holes = None
        wrist_holes = None
        look_flange = None
        selected = None
        last_choice = None
        targets = side_targets(current, upper_approach, "right")
        travel = path_travel_deg(current, targets)
        if travel > 40. and not args.allow_large_move:
            print(f"上孔接近单段 {travel:.1f}°。确认后加 --allow-large-move。", flush=True)
            wait_line("输入 RELEASE 结束。", {"RELEASE"}, current, right_active)
            return
        print(f"示教轨迹走到第 {UPPER_APPROACH_INDEX + 1} 点，单段最大 {travel:.1f}°。"
              f"第 {HEAD_LOOK_POINT} 点给瓦片编号，输入序号后拆那一块。"
              f"第 {WRIST_LOOK_POINT} 点的孔心用来塞入，姿态角不用。"
              "先到正对孔的示教关节，再沿钻头推进。右臂到第 3 点时左臂开始抓托盘。",
              flush=True)
        try:
            for index, target in enumerate(targets, 1):
                speed_scale = 2. if index in APPROACH_DOUBLE_SPEED_POINTS else 1.
                move(f"上孔接近{index}", target, right_active, minimum=0.8, speed_scale=speed_scale)
                if index == HEAD_LOOK_POINT:
                    if left_tray.phase == "idle":
                        here = np.rad2deg(current[:7])
                        steps = [here] + [np.asarray(row, dtype=float) for row in LEFT_CARRY_DEG]
                        biggest = max(float(np.max(np.abs(b - a))) for a, b in zip(steps, steps[1:]))
                        if biggest > 40. and not args.allow_large_move:
                            print(f"左臂托盘单段 {biggest:.1f}°。确认后加 --allow-large-move。",
                                  flush=True)
                            wait_line("输入 RELEASE 结束。", {"RELEASE"}, current, right_active)
                            return
                        left_tray.start(time.monotonic(), here)
                    head_holes, _stamp, head_image = look("head", index)
                    numbered = number_tiles(head_holes)
                    source = host_result_image(head_image)
                    saved = None
                    if source is not None:
                        try:
                            saved = draw_tile_numbers(source, numbered)
                        except (OSError, RuntimeError) as exc:
                            print(f"结果图没有标上序号：{exc}", flush=True)
                    if saved is not None:
                        print(f"结果图：{saved}", flush=True)
                        show_choice_image(saved)
                    for tile in numbered:
                        center = tile.get("pixel_center")
                        pixels = "无" if center is None else f"{float(center[0]):.0f}, {float(center[1]):.0f}"
                        print(f"  {int(tile['choice'])}: 检测编号 T{tile['tile']}，像素 {pixels}", flush=True)
                    last_choice = max(int(tile["choice"]) for tile in numbered)
                    choices = {str(int(tile["choice"])) for tile in numbered}
                    answer = wait_line(
                        "输入瓦片序号就拆那一块，或输入 RELEASE 结束。",
                        choices | {"RELEASE"}, current, right_active)
                    if answer == "RELEASE":
                        return
                    selected = tile_with_choice(numbered, int(answer))
                    if selected is None:
                        print(f"没有 {answer} 号瓦片。停在当前位置。", flush=True)
                        wait_line("输入 RELEASE 结束。", {"RELEASE"}, current, right_active)
                        return
                    chosen_head = holes_from_fixed_camera(
                        head_base_cam, [selected["upper"], selected["lower"]])
                    print(f"拆 {int(selected['choice'])} 号"
                          f"（这一帧检测编号 T{selected['tile']}）。"
                          "下面是头部相机在右臂基座下的 6D 位姿。", flush=True)
                    for role, hole in zip(("上", "下"), chosen_head):
                        pose = flange_xyzabc(kine, hole["pose"])
                        print(f"  {role}孔 头部 XYZABC mm/deg {np.round(pose, 1).tolist()}", flush=True)
                    print(f"第 {WRIST_LOOK_POINT} 点用右臂相机对比，再走到第 {UPPER_APPROACH_INDEX + 1} 点。",
                          flush=True)
                elif index == WRIST_LOOK_POINT:
                    wrist_holes, _stamp, _wrist_image = look("wrist", index)
                    look_flange = flange_tools.flange_pose(kine, np.rad2deg(current[7:14]))
                    print("第 6 点的孔心用来对准和塞入，不用孔的姿态角。", flush=True)
        except RuntimeError as exc:
            print(f"{exc}。停在当前位置。", flush=True)
            wait_line("输入 RELEASE 结束。", {"RELEASE"}, current, right_active)
            return
        if selected is None or not wrist_holes or look_flange is None:
            print("没有选定瓦片，或第 6 点没有拿到螺孔，不塞入。", flush=True)
            wait_line("输入 RELEASE 结束。", {"RELEASE"}, current, right_active)
            return
        camera_axis = look_flange[:3, :3] @ hole_flange_cam[:3, 2]
        base_holes = holes_in_base(look_flange, hole_flange_cam, wrist_holes)
        head_base = holes_from_fixed_camera(
            head_base_cam, [selected["upper"], selected["lower"]])
        tiles = tiles_from_holes(base_holes)
        labeled, notes = ([], [])
        if tiles:
            labeled, notes = label_tiles_from_head(tiles, head_base, camera_axis)
            for note in notes:
                print(note, flush=True)
        chosen = int(selected["choice"])
        matched = closest_tile(tiles, head_base[0]["pose"], head_base[1]["pose"]) if tiles else None
        if matched is None:
            print(f"{chosen} 号瓦片的右臂相机没有成对螺孔，不能和头部对比。", flush=True)
        else:
            print(f"{chosen} 号瓦片，右臂这一帧检测编号 T{matched['tile']}。位置误差是右臂减头部。",
                  flush=True)
            for role, head_hole, wrist_hole in (
                    ("上", head_base[0], matched["upper"]),
                    ("下", head_base[1], matched["lower"])):
                wrist_pose = flange_xyzabc(kine, wrist_hole["pose"])
                delta = hole_pose_delta(head_hole["pose"], wrist_hole["pose"], camera_axis)
                print(f"  {role}孔 右臂 XYZABC mm/deg {np.round(wrist_pose, 1).tolist()}", flush=True)
                print(f"  {role}孔 误差 位置 {delta['position_mm']:.1f} mm，"
                      f"侧向 {delta['lateral_mm']:.1f} mm，沿轴线 {delta['depth_mm']:.1f} mm，"
                      f"姿态 {delta['rotation_deg']:.2f}°", flush=True)
        if len(labeled) == 1:
            tile = labeled[0]
            pose_from = "右臂相机"
        else:
            tile = {"upper": head_base[0], "lower": head_base[1]}
            pose_from = "头部相机"
            print(f"右臂相机没有唯一对上 {chosen} 号瓦片。孔心改用头部相机，仍不用姿态角。", flush=True)
        def hole_stopped(result):
            if result is True:
                return False
            if result != "stop":
                wait_line("输入 RELEASE 结束。", {"RELEASE"}, current, right_active)
            return True

        edge_tile = last_choice is not None and chosen == last_choice
        if edge_tile:
            print(f"{chosen} 号是这一帧的最后一块瓦片。前 8 点不变，"
                  "上下孔改用靠边的正对和回退，塞入仍用孔心。返回不经过返回1，"
                  f"到返回2时电钻转 {RETURN_SPIN_SEC:g} 秒。",
                  flush=True)
            upper_face, upper_retreat, upper_spin = (
                LAST_UPPER_FACE_DEG, LAST_UPPER_RETREAT_DEG, 3)
            lower_face, lower_retreat, lower_spin = (
                LAST_LOWER_FACE_DEG, [LAST_LOWER_RETREAT_DEG], None)
        else:
            upper_face, upper_retreat, upper_spin = UPPER_STANDOFF_DEG, None, None
            lower_face, lower_retreat, lower_spin = LOWER_STANDOFF_DEG, None, None
        if hole_stopped(seat_taught(
                "上", upper_face, tile["upper"]["pose"][:3, 3], pose_from,
                upper_retreat, upper_spin)):
            return
        if hole_stopped(seat_taught(
                "下", lower_face, tile["lower"]["pose"][:3, 3], pose_from,
                lower_retreat, lower_spin)):
            return
        hand.command(0)
        if edge_tile:
            if not play_rows(coarse_return[1:], "返回", 2):
                return
        elif not play_rows(coarse_return, "返回"):
            return
        print(f"右臂已走到第 {len(coarse_rows())} 点，电钻保持停止。", flush=True)
        if left_tray.phase == "idle":
            print("左臂没有放回托盘，不取新瓦片。", flush=True)
        elif not install_new_tile():
            return
        wait_line("托住双臂后输入 RELEASE 结束。", {"RELEASE"}, current, both_active)
    finally:
        if interface is not None:
            interface.close()
        if gripper is not None:
            gripper.close()
        if hand is not None:
            hand.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
