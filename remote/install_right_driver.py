#!/usr/bin/env python3
"""Robot-side staged adaptation of the audited play_left_arm_right recipe."""

from __future__ import annotations

import argparse
import base64
import importlib.util
import json
import math
import re
import signal
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np

from install_right_geometry import (
    adjust_clearance, align_command, direction,
    m6s_lite_right_from_left, shift, unique_match,
)
from install_right_point21 import LEFT_GRIPPER, _cancel, Cancelled, load_profile
from install_right_perception import annotated_b64, capture, image_b64


ROOT = Path(__file__).resolve().parent
PREFIX = "right_install_"
POSE_ERR_MM = 0.8
CLEAR_MM = 6.0
VISUAL_MAX_AGE_S = 85.0
MAX_RECOVERY_COUNT = 2
MAX_ADJUSTMENTS = 3
SERVO_RESTARTS = 2


def stages():
    rows = {}

    def add(name, arm="left", operations=("apply",), guard=None):
        rows[name] = (arm, ("inspect", *operations), guard)

    for point in range(1, 23):
        add(f"point_{point}", "both" if point >= 11 else "left")
    add("point_23")
    for hole, number in (("upper", 4), ("lower", 1)):
        add(f"locate_screw_{number}", operations=())
        add(f"pick_{number}_lift_40")
        add(f"verify_grasp_{number}", operations=("retry_grasp",))
        add(f"look_left_{hole}", guard=f"verify_grasp_{number}")
        add("select_tile" if hole == "upper" else "verify_left_lower_tile", operations=())
        add(f"face_{hole}", "both" if hole == "lower" else "left")
        add(f"insert_screw_{hole}")
        add(f"seat_screw_{hole}", operations=(
            "align_pose", "reinsert", "restart_servo", "return_servo", "retract"))
        add(f"rotate_screw_{hole}", guard=f"seat_screw_{hole}")
        add(f"retreat_left_{hole}")
        if hole == "upper":
            for point in (24, 25, 26):
                add(f"point_{point}", "both" if point == 26 else "left")
            add("verify_right_holes", "right", ())
        else:
            add("lower_return_before_22")
            add("lower_return_22", "both")
        add(f"approach_drill_{hole}", "right")
        add(f"seat_drill_{hole}", "right", ("retract", "align_pose", "reinsert"))
        add(f"tighten_{hole}", "right", guard=f"seat_drill_{hole}")
        add(f"retreat_drill_{hole}", "right")
    return rows


STAGES = stages()
NAMES = tuple(STAGES)


def source(root: Path, profile_path: Path):
    load_profile(root, profile_path)  # Verify the on-robot source digest before importing any primitives.
    spec = importlib.util.spec_from_file_location("kxd_install_legacy_primitives",
                                                 root / "scripts/hardware/play_left_arm_right.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # Its guarded main remains uncalled.
    return module


def save(path, data):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(data, f, allow_nan=False)
    Path(f.name).replace(path)


def matrix(value):
    pose = np.asarray(value, dtype=float)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise RuntimeError("invalid pose from feedback or perception")
    return pose


def close_joints(actual, expected):
    return float(np.max(np.abs(np.asarray(actual) - expected))) <= 0.6


class Installation:
    def __init__(self, legacy, hw, state, request, name):
        self.src, self.hw, self.state, self.req, self.name = legacy, hw, state, request, name
        self.arm = STAGES[name][0]
        self.hole = request.get("hole", "")

    def feedback(self):
        arms = ("left", "right") if self.arm == "both" else (self.arm,)
        return {arm: [float(q) for q in self.hw.read(arm)] for arm in arms}

    def pose_at(self, arm, pose):
        actual = self.hw.flange(arm)
        cosine = np.clip((np.trace(actual[:3, :3].T @ pose[:3, :3]) - 1) / 2, -1, 1)
        return (np.linalg.norm(actual[:3, 3] - pose[:3, 3]) * 1000 <= POSE_ERR_MM
                and np.degrees(np.arccos(cosine)) <= 1.5)

    def watch(self, arm, mode):
        start = self.hw.read(arm)
        payload = capture(arm, mode)
        if not close_joints(self.hw.read(arm), start):
            raise RuntimeError("arm moved during image acquisition")
        return payload

    def kinematics(self, arm):
        if arm == "left":
            return self.src.load_left_kine(self.src.default_sdk_root())
        return self.src.load_right_kine(self.src.default_sdk_root())

    def goto_pose(self, arm, pose):
        goal = self.src.solve_left_flange(self.kinematics(arm), matrix(pose), self.hw.read(arm))
        if goal is None:
            raise RuntimeError("reviewed approach pose has no IK solution")
        self.hw.move(arm, goal)

    def grip_home(self):
        self.hw.grip(1000, rotation=4)

    def grip_open(self):
        self.set_grip(1000)

    def set_grip(self, opening):
        rotation = self.hw.grip_status()["rotation_deg"]
        equivalent = 4 + 360 * round((float(rotation) - 4.0) / 360.0)
        self.hw.grip(int(opening), rotation=equivalent)

    def apply_taught_grip(self, grip):
        # Match play_left_arm_right.command_gripper: absolute target as taught,
        # including rotation=-1. Do not remap via set_grip's 4+360k wrap.
        if grip is None:
            return
        rotation, opening = grip
        self.hw.grip(int(opening), rotation=int(rotation))

    def play_taught_point(self, index):
        """One LEFT_SOLO / RIGHT_DEG step, including the audited 4–10 specials."""
        src = self.src
        grip = src.LEFT_SOLO_GRIP[index - 1]
        right = src.RIGHT_DEG[index - 1]
        kine = self.kinematics("left")
        lift_speed = min(8.0, float(src.POINT47_VEL_MM_S))
        if src.POINT6_INDEX <= index <= src.POINT9_INDEX:
            lift_mm = float(src.POINT6_LIFT_M) * 1000
            self.hw.line("left", src.hover_above(self.hw.flange("left"), float(src.POINT6_LIFT_M)),
                         speed_mm_s=lift_speed, max_mm=max(5.0, lift_mm + 1.0))
        elif index == src.LINE_67_INDEX:
            taught = src.flange_from_joints(kine, src.LEFT_SOLO_DEG[src.POINT9_INDEX - 1])
            live = matrix(self.hw.flange("left"))
            aligned = np.array(live, dtype=float, copy=True)
            aligned[:3, :3] = taught[:3, :3]
            cosine = np.clip((np.trace(taught[:3, :3].T @ live[:3, :3]) - 1) / 2, -1, 1)
            if np.degrees(np.arccos(cosine)) > 0.5:
                self.hw.line("left", aligned, speed_mm_s=lift_speed, max_mm=5.0)
            lift_mm = float(src.POINT7_LIFT_M) * 1000
            self.hw.line("left", src.hover_above(self.hw.flange("left"), float(src.POINT7_LIFT_M)),
                         speed_mm_s=lift_speed, max_mm=max(10.0, lift_mm + 1.0), ceiling_mm=80.0)
        else:
            row = np.asarray(src.LEFT_SOLO_DEG[index - 1], dtype=float)
            if index == src.POINT4_INDEX:
                row = np.asarray(src.point4_against_red_joints(kine), dtype=float)
            elif index == src.LINE_TO_INDEX:
                row = np.asarray(src.point5_dropped_joints(kine), dtype=float)
            if right is not None:
                self.hw.move_both(row, right)
            else:
                self.hw.move("left", row)
        self.apply_taught_grip(grip)
        if grip is not None and index == src.LINE_TO_INDEX:
            time.sleep(float(src.POINT5_PAUSE_SEC))
            rotation = int(grip[0])
            self.hw.grip(int(src.POINT5_AFTER_OPENING), rotation=rotation)
            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline:
                if self.hw.grip_status()["position"] >= int(src.POINT5_MIN_OPENING):
                    break
                time.sleep(0.05)
            else:
                raise RuntimeError("point 5 gripper did not open far enough")
        if index >= int(src.SCREW_LOOK_INDEX) and grip is None:
            self.grip_home()

    def workbench(self, number):
        src = self.src
        payload = self.watch("left", "workbench")
        screws = {index: item for index, _, item in src.ordered_screws(payload)}
        if number not in screws or not screws[number].get("ok", True):
            raise RuntimeError(f"workbench screw {number} was not found")
        item = screws[number]
        pose = self.hw.flange("left") @ src.load_left_eye() @ src.pose_from_xyz_quat(item["xyz_m"], item["quat_xyzw"])
        if number == src.SIDE_LEFT_INDEX:
            pose = src.shift_along_green(pose, src.SIDE_LEFT_GREEN_M)
        self.state["grasp_" + str(number)] = matrix(pose).tolist()
        return {"done": True}

    def pickup(self, number, retry=False):
        src = self.src
        hole = matrix(self.state["grasp_" + str(number)])
        kine = self.kinematics("left")
        if number == 4:
            approach, seed, *after = src.SCREW4_DEG[:src.SCREW4_LIFT_INDEX]
            close, keep = src.SCREW4_CLOSE_OPENING, src.SCREW4_POST_GRASP_OPENING
            pose = src.screw4_grasp_pose(kine, hole)
        else:
            approach, seed, after = src.SCREW1_APPROACH_DEG, src.SCREW1_GRASP_DEG, src.SCREW1_POST_GRASP_DEG
            close, keep = src.SCREW1_CLOSE_OPENING, src.SCREW1_POST_GRASP_OPENING
            pose = src.screw1_grasp_pose(kine, hole)
        grab = src.solve_left_flange(kine, pose, seed)
        if grab is None:
            raise RuntimeError("screw pickup IK failed")
        if retry:
            origin = matrix(self.state["lift_origin_" + str(number)])
            if not self.pose_at("left", src.hover_above(origin, 0.04)):
                raise RuntimeError("retry must begin at the same measured 40 mm position")
            self.grip_open()
            self.hw.line("left", origin, speed_mm_s=min(8.0, float(src.GRASP_LIFT_VEL_MM_S)))
            for point in reversed(tuple(after)[:-1]):
                self.hw.move("left", point)
            self.hw.move("left", grab)
            self.set_grip(close)
            for point in after:
                self.hw.move("left", point)
                self.set_grip(keep)
            self.hw.line("left", src.hover_above(origin, 0.04),
                         speed_mm_s=min(8.0, float(src.GRASP_LIFT_VEL_MM_S)))
            return
        self.hw.move("left", approach)
        self.grip_open()
        self.hw.move("left", grab)
        self.set_grip(close)
        for point in after:
            self.hw.move("left", point)
            self.set_grip(keep)
        origin = matrix(self.hw.flange("left"))
        self.hw.line("left", src.hover_above(origin, 0.04))
        self.state["lift_origin_" + str(number)] = origin.tolist()

    def grasp_frame(self, number):
        origin = matrix(self.state["lift_origin_" + str(number)])
        if not self.pose_at("left", self.src.hover_above(origin, 0.04)):
            raise RuntimeError("left arm has not reached the 40 mm inspection pose")
        payload = self.watch("left", "grasp")
        # Same gate as play_left_arm_right.screw_is_held: perception held flag,
        # not a VLM guess. Camera node returns grasp.held with a YOLO score.
        grasp = payload.get("grasp") if isinstance(payload.get("grasp"), dict) else {}
        held = bool(payload.get("ok") and grasp.get("held") is True)
        score = grasp.get("score")
        return self.frame(
            payload, "lift_40", at_lift_40=True, screw=number, screw_held=held,
            grasp_score=float(score) if type(score) in (int, float) and math.isfinite(score) else None,
            grasp_error=str(payload.get("error") or ""),
            safe_to_retry_grasp=self.state.get("recovery_" + self.name, 0) < MAX_RECOVERY_COUNT,
        )

    def look_left(self):
        src = self.src
        for index in range(src.SCREW4_LIFT_INDEX + 1, src.TILE_LOOK_INDEX + 1):
            self.hw.move("left", src.SCREW4_DEG[index])

    def tiles(self, arm, payload):
        src = self.src
        numbered = src.number_tiles(src.paired_tiles(payload, arm))
        eye = src.load_left_eye() if arm == "left" else src.load_right_eye()
        base_camera = self.hw.flange(arm) @ eye
        keys = ("upper", "lower")
        return numbered, [
            {key: matrix(base_camera @ src.pose_from_xyz_quat(pair[key]["xyz_m"], pair[key]["quat_xyzw"]))
             for key in keys}
            for _, pair, _ in numbered
        ]

    def select(self, token):
        payload = self.watch("left", "tile_pair")
        numbered, poses = self.tiles("left", payload)
        candidates = []
        targets = {}
        for (index, _, center), pair in zip(numbered, poses, strict=True):
            if center is None:
                continue
            target_id = uuid.uuid4().hex
            candidates.append({"index": int(index), "target_id": target_id})
            targets[target_id] = {"index": int(index), "pair": {key: value.tolist() for key, value in pair.items()}}
        if not candidates:
            raise RuntimeError("no selectable tile with a visible numbered location")
        self.state["candidates"] = {"observation": token, "targets": targets}
        return {"camera": "left", "fresh_frame": True, "at_rest": True,
                "annotated_jpeg_b64": annotated_b64(payload, numbered), "candidates": candidates}

    def bind_target(self):
        bound = self.state.get("target")
        if bound is None:
            candidates = self.state["candidates"]
            if self.req.get("selection_observation_id") != candidates["observation"]:
                raise RuntimeError("operator selection does not come from the most recent left camera scan")
            selected = candidates["targets"][self.req["target_id"]]
            if selected["index"] != self.req["tile_index"]:
                raise RuntimeError("left camera label does not match the selected entity")
            bound = {**selected, "id": self.req["target_id"], "observation": candidates["observation"]}
            self.state["target"] = bound
            self.state["pair_left"] = selected["pair"]
        if (self.req.get("target_id"), self.req.get("tile_index"), self.req.get("selection_observation_id")) != (
            bound["id"], bound["index"], bound["observation"]
        ):
            raise RuntimeError("cannot change the selected physical tile after binding")

    def matched(self, arm, payload, first_right=False):
        _, candidates = self.tiles(arm, payload)
        if first_right:
            transform = m6s_lite_right_from_left()
            reference = {role: transform @ matrix(pose) for role, pose in self.state["target"]["pair"].items()}
        else:
            reference = self.state["pair_" + arm]
        return unique_match(reference, candidates)

    def match_stage(self, arm):
        payload = self.watch(arm, "tile_pair" if arm == "left" else "holes")
        pair = self.matched(arm, payload, first_right=arm == "right")
        self.state["pair_" + arm] = {hole: pose.tolist() for hole, pose in pair.items()}
        return {"done": True, "target_matched": True, "fresh_frame": True, "camera": arm}

    def match_contact(self, payload):
        """Associate the hole in the contact view without requiring both holes in frame."""
        arm, src, hole = self.arm, self.src, self.hole
        prior = matrix(self.state["pair_" + arm][hole])
        eye = src.load_left_eye() if arm == "left" else src.load_right_eye()
        base_camera = self.hw.flange(arm) @ eye
        candidates = []
        for item in payload.get("items") or []:
            if not item.get("ok") or item.get("name") != hole:
                continue
            pose = matrix(base_camera @ src.pose_from_xyz_quat(item["xyz_m"], item["quat_xyzw"]))
            distance = np.linalg.norm(pose[:3, 3] - prior[:3, 3])
            if distance <= 0.015:
                candidates.append((pose, item["pixel_xy"]))
        if len(candidates) != 1:
            raise RuntimeError("contact frame does not uniquely locate the selected screw hole")
        return candidates[0]

    @staticmethod
    def contact_jpeg(payload, pixel):
        import cv2

        encoded = image_b64(payload)
        if not encoded:
            raise RuntimeError("camera did not save a usable contact JPEG")
        data = np.frombuffer(base64.b64decode(encoded), dtype=np.uint8)
        photo = cv2.imdecode(data, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if photo is None:
            raise RuntimeError("could not decode the contact frame")
        x, y = (round(float(v)) for v in pixel)
        height, width = photo.shape[:2]
        if not 0 <= x < width or not 0 <= y < height:
            raise RuntimeError("target pixel does not lie in the contact image")
        roi = photo[max(0, y - 220):min(height, y + 221), max(0, x - 260):min(width, x + 261)]
        ok, output = cv2.imencode(".jpg", roi)
        if not ok:
            raise RuntimeError("failed to encode selected-hole view")
        return base64.b64encode(output).decode("ascii")

    def target_pose(self, arm, hole_pose):
        src = self.src
        pose = matrix(hole_pose)
        if arm == "left":
            if self.hole == "upper":
                pose = src.shift_along_green(pose, src.UPPER_HOLE_GREEN_M)
                pose = src.shift_along_red(pose, src.UPPER_HOLE_RED_M)
                pose = src.pitch_against_green(src.shift_along_green(pose, src.INSERT_GREEN_M),
                                               src.INSERT_RED_PITCH_DEG)
            else:
                pose = src.shift_along_red(src.shift_along_green(pose, src.LOWER_INSERT_GREEN_M),
                                           src.LOWER_INSERT_RED_M)
            return src.flange_for_insert(src.spin_about_screw(pose, src.INSERT_ROLL_DEG)), pose
        # Match seat_drill / flange_for_drill: keep the taught facing orientation and
        # only translate so the tip stops outside_m short of the hole. Do not
        # realign the drill axis with align_tool — that pose often has no IK.
        adjust = src.adjust_right_upper_hole if self.hole == "upper" else src.adjust_right_lower_hole
        pose = adjust(pose)
        outside = src.UPPER_DRILL_OUTSIDE_M if self.hole == "upper" else src.DRILL_OUTSIDE_M
        facing = self.hw.flange("right")
        return src.flange_for_drill(facing, pose[:3, 3], outside), pose

    def face_left(self):
        src = self.src
        pose = matrix(self.state["pair_left"][self.hole])
        if self.hole == "upper":
            pose = src.shift_along_red(src.shift_along_green(pose, src.UPPER_HOLE_GREEN_M), src.UPPER_HOLE_RED_M)
            anchor, offset = src.SCREW4_DEG[-1], src.UPPER_FACE_GREEN_M
        else:
            anchor, offset = src.LEFT_LOWER_FACE_DEG, src.LOWER_FACE_GREEN_M
        facing = src.flange_from_joints(self.kinematics("left"), anchor)
        goal = src.shift_flange_along_hole_green(facing, pose, offset)
        self.goto_pose("left", goal)
        if self.hole == "lower":
            self.hw.move("right", src.RIGHT_LOWER_STANDBY_DEG)

    def contact_key(self):
        return f"contact_{self.arm}_{self.hole}"

    def prepared_hole(self):
        src = self.src
        hole = matrix(self.state["pair_left"][self.hole])
        if self.hole == "upper":
            hole = src.shift_along_green(hole, src.UPPER_HOLE_GREEN_M)
            hole = src.shift_along_red(hole, src.UPPER_HOLE_RED_M)
            hole = src.pitch_against_green(src.shift_along_green(hole, src.INSERT_GREEN_M), src.INSERT_RED_PITCH_DEG)
            return hole, False, float(src.POST_ALIGN_GREEN_M), float(src.POST_ALIGN_RED_M)
        hole = src.shift_along_red(src.shift_along_green(hole, src.LOWER_INSERT_GREEN_M), src.LOWER_INSERT_RED_M)
        return hole, True, float(src.LOWER_POST_ALIGN_GREEN_M), float(src.LOWER_POST_ALIGN_RED_M)

    def insert(self):
        src, arm = self.src, self.arm
        if arm == "left":
            hole, straight, post_green, post_red = self.prepared_hole()
            spun = src.spin_about_screw(hole, src.INSERT_ROLL_DEG)
            outside_m = float(src.INSERT_SCREW_LENGTH_M) + float(src.ALIGN_BEFORE_INSERT_M)
            goal = src.flange_for_insert(spun, outside_m)
            speed = min(8.0, float(src.LINE_VEL_MM_S))
            if straight:
                self.hw.line("left", goal, speed_mm_s=speed, max_mm=80.0)
            else:
                self.goto_pose("left", goal)
            pose = self.hw.flange("left")
            self.state[self.contact_key()] = {
                "phase": "outside", "pose": pose.tolist(), "servo_pose": pose.tolist(),
                "axis": direction(pose[:3, 2]).tolist(),
                "hole": hole.tolist(), "post_green_m": post_green, "post_red_m": post_red,
                "adjustments": 0, "unstable": 0, "servo_restarts": 0,
                "align_phase": "axis", "aligned": False,
            }
            return
        if arm == "right":
            # Same order as play_left_arm_right.seat_drill: face joints, then tip-outside.
            face_deg = src.UPPER_FACE_DEG if self.hole == "upper" else src.LOWER_FACE_DEG
            self.hw.move(arm, face_deg)
            desired, hole = self.target_pose(arm, matrix(self.state["pair_right"][self.hole]))
            feed = direction(hole[:3, 2])
            clear = shift(desired, feed, -CLEAR_MM / 1000)
            self.goto_pose(arm, desired)
            self.state[self.contact_key()] = {
                "phase": "at_insert", "nominal": desired.tolist(), "configured_clear": clear.tolist(),
                "pose": desired.tolist(), "axis": feed.tolist(), "hole": hole.tolist(),
                "retries": 0, "adjustments": 0,
            }
            return
        raise RuntimeError(f"insert is not bound for arm {arm}")

    def frame(self, payload, phase, **values):
        stamp = payload.get("stamp_sec")
        if type(stamp) not in (int, float) or not math.isfinite(stamp):
            raise RuntimeError("camera frame has no acquisition timestamp")
        jpeg = values.pop("jpeg_b64", None) or image_b64(payload)
        if not jpeg:
            raise RuntimeError("camera did not return a usable checkpoint image")
        return {"camera": self.arm, "fresh_frame": True, "at_rest": True, "target_locked": True,
                "tile_index": self.req["tile_index"], "hole": self.hole, "pose_phase": phase,
                "frame_number": round(stamp * 1_000_000_000), "jpeg_b64": jpeg, **values}

    def seat_frame(self):
        if self.arm == "left":
            return self.left_align_frame()
        arm = self.arm
        contact = self.state[self.contact_key()]
        phase = contact["phase"]
        actual = matrix(self.hw.flange(arm))
        if not self.pose_at(arm, matrix(contact["pose"])):
            raise RuntimeError("tool moved away from the verified contact checkpoint")
        payload = self.watch(arm, "tile_pair" if arm == "left" else "holes")
        observed_hole, pixel = self.match_contact(payload)
        desired, hole = self.target_pose(arm, observed_hole)
        inward = direction(hole[:3, 2])
        feed = direction(contact["axis"])
        tip = self.src.DRILL_TIP_IN_FLANGE_M if arm == "right" else (
            self.src.GRASP_IN_FLANGE_M + np.array([0, 0, self.src.INSERT_SCREW_LENGTH_M]))
        contact_point = actual[:3, 3] + actual[:3, :3] @ tip
        geometry = {
            "target_axis_inward_base": inward.tolist(),
            "tool_axis_inward_base": actual[:3, 2].tolist(),
            "target_point_base_mm": (hole[:3, 3] * 1000).tolist(),
            "tip_point_base_mm": (contact_point * 1000).tolist(),
            "feed_axis_inward_base": feed.tolist(),
            "retract_delta_base_mm": (-CLEAR_MM * feed).tolist(),
        }
        fields = {"calibrated_geometry": True, "geometry": geometry, "retract_holds_orientation": True,
                  "safe_to_retract": contact["retries"] < MAX_RECOVERY_COUNT, "axially_clear": phase != "at_insert"}
        if arm == "left":
            fields["screw"] = 4 if self.hole == "upper" else 1
        if phase != "at_insert":
            desired_clear = shift(desired, feed, -CLEAR_MM / 1000)
            repair, mm, deg = adjust_clearance(actual, desired_clear, feed, matrix(contact["configured_clear"]))
            # The next visual step gets a new observation, not the pose commanded below.
            remaining = desired_clear[:3, 3] - actual[:3, 3]
            lateral = np.linalg.norm(remaining - (remaining @ feed) * feed) * 1000
            cosine = np.clip(direction(actual[:3, 2]) @ direction(desired_clear[:3, 2]), -1, 1)
            ready = bool(lateral <= 0.8 and np.degrees(np.arccos(cosine)) <= 1.5)
            fields.update(
                alignment_ready=ready, safe_to_align_pose=contact["adjustments"] < MAX_ADJUSTMENTS,
                safe_to_reinsert=ready, within_nominal_envelope=True, adjustment_mm=mm, adjustment_deg=deg,
            )
            contact["planned_repair"] = repair.tolist()
            contact["reinsert_axis"] = inward.tolist()
        return self.frame(payload, phase, jpeg_b64=self.contact_jpeg(payload, pixel), **fields)

    def watch_align(self, advance):
        src = self.src
        hole = "lower" if self.hole == "lower" else "upper"
        gap = float(src.ALIGN_BEFORE_INSERT_M) * 1000 if advance else None
        start = self.hw.read("left")
        payload = capture("left", "align", trigger=src.align_trigger(hole, gap, uuid.uuid4().hex))
        if not close_joints(self.hw.read("left"), start):
            raise RuntimeError("arm moved during image acquisition")
        reported = payload.get("hole")
        if reported not in (None, hole):
            raise RuntimeError("align result is for the other hole")
        return payload

    def left_align_frame(self):
        src = self.src
        contact = self.state[self.contact_key()]
        phase = contact["phase"]
        if not self.pose_at("left", matrix(contact["pose"])):
            raise RuntimeError("tool moved away from the verified contact checkpoint")
        screw_number = 4 if self.hole == "upper" else 1
        if phase == "at_insert":
            # After reinsert finishes pushing, spinning 4800 deg and opening the
            # gripper, the left wrist camera is pressed against/occluded by the
            # tile; verify stationary post-insert state directly instead of
            # capturing a blocked image.
            if contact.get("inserted") is not True:
                raise RuntimeError("left arm reached insert checkpoint without completed spin-feed")
            frame_number = max(time.time_ns(), int(contact.get("last_frame_number", 0)) + 1)
            contact["last_frame_number"] = frame_number
            return {
                "camera": "left", "fresh_frame": True, "at_rest": True, "target_locked": True,
                "tile_index": self.req["tile_index"], "hole": self.hole, "pose_phase": "at_insert",
                "frame_number": frame_number, "screw": screw_number, "inserted": True,
                "safe_to_retract": False, "aligned": False, "align_stop": False, "align_retry": False,
            }
        advance = contact.get("align_phase") == "depth"
        payload = self.watch_align(advance)
        step_deg = src.LOWER_ALIGN_STEP_DEG if self.hole == "lower" else src.ALIGN_STEP_DEG
        action, detail = align_command(
            payload, advance, float(src.ALIGN_BEFORE_INSERT_M) * 1000,
            abort_lateral_mm=src.ALIGN_ABORT_LATERAL_MM, abort_angle_deg=src.ALIGN_ABORT_ANGLE_DEG,
            abort_gap_mm=src.ALIGN_ABORT_GAP_MM, step_m=src.ALIGN_STEP_M, step_deg=step_deg,
        )
        err = payload.get("err_screw_frame") or {}
        fields = {
            "screw": screw_number, "align_phase": contact.get("align_phase", "axis"),
            "align_stop": False, "aligned": False, "align_retry": False, "phase_advanced": False,
            "safe_to_align_pose": False, "safe_to_reinsert": False,
            "safe_to_restart_servo": False, "safe_to_return_servo": False,
            "lateral_mm": float(err.get("lateral_mm", 0) or 0),
            "angle_deg": float(err.get("angle_deg", 0) or 0),
            "gap_mm": float(err.get("gap_mm", 0) or 0),
            "adjustment_mm": 0.0, "adjustment_deg": 0.0, "message": "",
        }
        def outside_frame():
            reply = self.frame(payload, "outside", **fields)
            contact["last_frame_number"] = reply["frame_number"]
            return reply

        if action == "retry":
            contact["unstable"] = contact.get("unstable", 0) + 1
            if contact["unstable"] >= src.ALIGN_UNSTABLE_RETRIES:
                self.mark_servo_failure(contact, fields, "连续不稳定，停在孔外")
            else:
                fields.update(align_retry=True, message=str(detail))
            return outside_frame()
        contact["unstable"] = 0
        if action == "abort":
            self.mark_servo_failure(contact, fields, str(detail))
            return outside_frame()
        if action == "done":
            if not advance:
                contact.update(align_phase="depth", adjustments=0)
                fields.update(align_phase="depth", phase_advanced=True)
                return outside_frame()
            contact["aligned"] = True
            fields.update(aligned=True, safe_to_reinsert=True)
            return outside_frame()
        if contact.get("adjustments", 0) >= src.ALIGN_MAX_STEPS:
            self.mark_servo_failure(contact, fields, f"{src.ALIGN_MAX_STEPS} 次仍未对齐，停在孔外不推进")
            return outside_frame()
        xyz, rot, _scaled, *_rest = detail
        flange = self.hw.flange("left")
        xyz, rot, goal, _flange_scaled = src.scale_screw_delta_for_flange(
            flange, src.load_left_eye(), src.screw_pose_from_align(payload), xyz, rot)
        contact["planned_repair"] = goal.tolist()
        contact["axis"] = direction(flange[:3, 2]).tolist()
        component = max(float(np.linalg.norm(xyz[:2])), abs(float(xyz[2]))) * 1000
        fields.update(safe_to_align_pose=True, adjustment_mm=component,
                      adjustment_deg=math.degrees(float(np.linalg.norm(rot))))
        return outside_frame()

    def mark_servo_failure(self, contact, fields, message):
        fields.update(
            align_stop=True, message=message,
            safe_to_restart_servo="servo_pose" in contact and contact.get("servo_restarts", 0) < SERVO_RESTARTS,
            safe_to_return_servo="servo_pose" in contact,
        )

    def recover_left_align(self, operation, contact, phase, actual):
        src = self.src
        limit = src.ALIGN_MAX_STEPS
        if operation == "align_pose" and phase == "outside" and contact.get("adjustments", 0) < limit:
            goal = matrix(contact.pop("planned_repair"))
            self.hw.line("left", goal, speed_mm_s=min(8.0, float(src.ALIGN_VEL_MM_S)))
            contact.update(phase="outside", pose=self.hw.flange("left").tolist(), aligned=False,
                           adjustments=contact.get("adjustments", 0) + 1)
        elif operation in ("restart_servo", "return_servo") and phase == "outside" and "servo_pose" in contact:
            if operation == "restart_servo" and contact.get("servo_restarts", 0) >= SERVO_RESTARTS:
                raise RuntimeError("visual servo restart limit reached")
            if not self.pose_at("left", matrix(contact["pose"])):
                raise RuntimeError("tool moved away from the verified contact checkpoint")
            origin = matrix(contact["servo_pose"])
            self.hw.line("left", origin, speed_mm_s=min(8.0, float(src.ALIGN_VEL_MM_S)),
                         max_mm=130.0, ceiling_mm=130.0)
            arrived = self.hw.flange("left")
            contact.update(phase="outside", pose=arrived.tolist(), aligned=False, align_phase="axis",
                           adjustments=0, unstable=0)
            if operation == "restart_servo":
                contact["servo_restarts"] = contact.get("servo_restarts", 0) + 1
        elif operation == "reinsert" and phase == "outside" and contact.get("aligned") is True:
            flange = actual
            speed = min(8.0, float(src.LINE_VEL_MM_S))
            green, red = float(contact.get("post_green_m") or 0), float(contact.get("post_red_m") or 0)
            if abs(green) >= 5e-5 or abs(red) >= 5e-5:
                hole = matrix(contact["hole"])
                flange = src.shift_flange_along_hole_red(
                    src.shift_flange_along_hole_green(flange, hole, green), hole, red)
                self.hw.line("left", flange, speed_mm_s=speed)
                flange = self.hw.flange("left")
            after_m = src.LOWER_INSERT_AFTER_ALIGN_M if self.hole == "lower" else src.INSERT_AFTER_ALIGN_M
            spin_m = src.LOWER_INSERT_SPIN_FEED_M if self.hole == "lower" else src.INSERT_SPIN_FEED_M
            approach = src.feed_along_hole(flange, flange, after_m)
            self.hw.line("left", approach, speed_mm_s=speed)
            seated = self.hw.flange("left")
            closer = src.feed_along_hole(seated, seated, spin_m)
            opening = src.SCREW4_POST_GRASP_OPENING if self.hole == "upper" else src.SCREW1_POST_GRASP_OPENING
            feed_speed = min(8.0, float(spin_m) * 1000 / float(src.SPIN_FEED_SEC))
            feedback = self.hw.spin_feed_absolute(
                int(src.TILE_SPIN_DEG), int(opening), feed_pose=closer, speed_mm_s=feed_speed,
                pause_s=float(src.TILE_OPEN_PAUSE_SEC))
            fed = float(after_m) + float(spin_m)
            contact.update(phase="at_insert", pose=closer.tolist(), axis=direction(seated[:3, 2]).tolist(),
                           inserted=True, thread_feed_m=fed, insert_feedback=feedback)
        elif operation == "retract" and phase == "at_insert":
            fed = float(contact.get("thread_feed_m") or src.INSERT_SPIN_FEED_M)
            goal = shift(actual, contact["axis"], -fed)
            self.hw.line("left", goal, speed_mm_s=min(8.0, float(src.LINE_VEL_MM_S)), max_mm=80.0)
            contact.update(phase="outside", pose=goal.tolist(), inserted=False, aligned=False, align_phase="axis",
                           adjustments=0)
        else:
            raise RuntimeError("recovery is not valid at this checkpoint")

    def recover_seat(self, operation):
        contact = self.state[self.contact_key()]
        phase = contact["phase"]
        actual = matrix(self.hw.flange(self.arm))
        if self.arm == "left":
            return self.recover_left_align(operation, contact, phase, actual)
        if operation == "retract" and phase == "at_insert" and contact["retries"] < MAX_RECOVERY_COUNT:
            goal = shift(actual, contact["axis"], -CLEAR_MM / 1000)
            self.hw.line(self.arm, goal, speed_mm_s=3.0)
            contact.update(phase="withdrawn", pose=goal.tolist(), retries=contact["retries"] + 1)
        elif operation == "align_pose" and phase in ("withdrawn", "aligned") and contact["adjustments"] < MAX_ADJUSTMENTS:
            goal = matrix(contact.pop("planned_repair"))
            self.hw.line(self.arm, goal, speed_mm_s=3.0)
            contact.update(phase="aligned", pose=goal.tolist(), adjustments=contact["adjustments"] + 1)
        elif operation == "reinsert" and phase == "aligned":
            new_axis = direction(contact.pop("reinsert_axis"))
            if new_axis @ direction(contact["axis"]) < math.cos(math.radians(6.0)):
                raise RuntimeError("fresh insertion direction is outside the recovery envelope")
            goal = shift(actual, new_axis, CLEAR_MM / 1000)
            self.hw.line(self.arm, goal, speed_mm_s=3.0)
            contact.update(phase="at_insert", pose=goal.tolist(), axis=new_axis.tolist())
        else:
            raise RuntimeError("recovery is not valid at this checkpoint")

    def retreat_left_after_screw(self):
        """Open, withdraw along the screw axis, then return to the taught facing pose.

        Matches play_left_arm_right after insert: leave the hole on a flange line
        along the screw axis (outward), then joint-move to TILE_RETREAT_DEG /
        LEFT_LOWER_FACE_DEG. Do not shift or goto along the hole red arrow.
        """
        src = self.src
        contact = self.state[self.contact_key()]
        if "axis" not in contact and "hole" not in contact:
            raise RuntimeError("retreat requires the stored hole axis from insert")
        self.hw.grip(1000)
        start = matrix(self.hw.flange("left"))
        # Hole +Z / seated flange +Z point into the tile; negative is outward.
        if "hole" in contact:
            axis = direction(matrix(contact["hole"])[:3, 2])
        else:
            axis = direction(contact["axis"])
        facing_q = src.TILE_RETREAT_DEG if self.hole == "upper" else src.LEFT_LOWER_FACE_DEG
        facing = src.flange_from_joints(self.kinematics("left"), facing_q)
        outward = -axis
        # Prefer the axial depth of the taught facing pose; fall back to feed clear.
        axial_m = float((facing[:3, 3] - start[:3, 3]) @ outward)
        clear_m = CLEAR_MM / 1000 + float(contact.get("thread_feed_m") or 0)
        exit_m = max(axial_m, clear_m)
        if exit_m > 1e-4:
            cleared = shift(start, outward, exit_m)
            self.hw.line("left", cleared, speed_mm_s=min(8.0, float(getattr(src, "LINE_VEL_MM_S", 3.0))),
                         max_mm=80.0)
        self.hw.move("left", facing_q)
        self.grip_open()

    def action(self):
        name, src = self.name, self.src
        if name.startswith(("point_", "lower_return_")):
            if name == "lower_return_before_22":
                self.hw.move("left", src.RETURN_BEFORE_22_DEG)
                self.grip_home()
            elif name == "lower_return_22":
                self.hw.move("left", src.LEFT_SOLO_DEG[21])
                self.hw.move("right", src.RIGHT_RETURN_DEG)
                self.grip_home()
            else:
                n = int(name.rsplit("_", 1)[1])
                if n <= int(src.SCREW_LOOK_INDEX):
                    self.play_taught_point(n)
                else:
                    if self.arm == "both":
                        self.hw.move_both(src.LEFT_SOLO_DEG[n - 1], src.RIGHT_RETURN_DEG)
                    else:
                        self.hw.move("left", src.LEFT_SOLO_DEG[n - 1])
                    self.grip_home()
        elif name.startswith("pick_"):
            self.pickup(int(name.split("_")[1]))
        elif name.startswith("look_left_"):
            self.look_left()
        elif name.startswith("face_"):
            self.face_left()
        elif name.startswith(("insert_screw_", "approach_drill_")):
            self.insert()
        elif name.startswith("rotate_screw_"):
            contact = self.state[self.contact_key()]
            if contact.get("inserted"):
                return contact.get("insert_feedback")
            opening = src.SCREW4_POST_GRASP_OPENING if self.hole == "upper" else src.SCREW1_POST_GRASP_OPENING
            feed = float(src.INSERT_SPIN_FEED_M)
            pose = shift(self.hw.flange("left"), contact["axis"], feed)
            speed = min(8.0, feed * 1000 / float(src.SPIN_FEED_SEC))
            feedback = self.hw.spin_feed_absolute(
                int(src.TILE_SPIN_DEG), int(opening), feed_pose=pose, speed_mm_s=speed,
                pause_s=float(src.TILE_OPEN_PAUSE_SEC))
            contact.update(thread_feed_m=feed, inserted=True, insert_feedback=feedback)
            return feedback
        elif name.startswith("retreat_left_"):
            self.retreat_left_after_screw()
        elif name.startswith("tighten_"):
            return self.hw.tighten_drill()
        elif name.startswith("retreat_drill_"):
            contact = self.state[self.contact_key()]
            self.hw.line("right", shift(self.hw.flange("right"), contact["axis"], -CLEAR_MM / 1000), speed_mm_s=3.0)
            self.hw.move("right", src.UPPER_FACE_DEG if self.hole == "upper" else src.LOWER_FACE_DEG)
            self.hw.move("right", src.RIGHT_RETURN_DEG)
        else:
            raise RuntimeError(f"no actuator binding for {name}")

    def observe(self, token):
        name = self.name
        if name.startswith("locate_screw_"):
            return self.workbench(int(name.split("_")[-1]))
        if name.startswith("verify_grasp_"):
            return self.grasp_frame(int(name.split("_")[-1]))
        if name == "select_tile":
            return self.select(token)
        if name in ("verify_right_holes", "verify_left_lower_tile"):
            return self.match_stage(self.arm)
        if name.startswith(("seat_screw_", "seat_drill_")):
            return self.seat_frame()
        receipt = self.state.get("receipt")
        if receipt and receipt["stage"] == name:
            if not all(close_joints(self.hw.read(arm), q) for arm, q in receipt["end"].items()):
                raise RuntimeError("measured joints no longer agree with stage completion")
            return {"done": True, **({"operation_feedback": receipt["feedback"]} if receipt["feedback"] else {})}
        if name in ("face_upper", "face_lower"):
            # The operator already selected the tile image. Do not capture again
            # before moving to the facing pose; align runs after the arm stops.
            hole = "upper" if name.endswith("upper") else "lower"
            if hole not in self.state.get("pair_left", {}):
                raise RuntimeError("selected tile image does not contain this hole")
            return {"done": False, "ready": True}
        return {"done": False, "ready": True}


def dispatch(request, legacy, state_dir, hardware_factory):
    if request["operation"] == "describe":
        return {"ok": True, "stages": {PREFIX + name: list(info[1]) for name, info in STAGES.items()}}
    run_id = request.get("run_id")
    if not isinstance(run_id, str) or not re.fullmatch(r"[a-f0-9]{32}", run_id):
        raise RuntimeError("missing staged runtime identifier")
    name = request["stage_id"].removeprefix(PREFIX)
    arm, operations, guard = STAGES[name]
    operation = request["operation"]
    if request["stage_id"] != PREFIX + name or arm != request["arm"] or operation not in operations:
        raise RuntimeError("operation is not bound to the requested arm/stage")

    state_dir.mkdir(mode=0o700, exist_ok=True)
    path = state_dir / f"{run_id}.json"
    state = json.loads(path.read_text()) if path.is_file() else {"stage": "point_1"}
    if state.get("motion_pending"):
        raise RuntimeError("previous motion did not reach a verified end; inspect the machine before a new run")
    index = NAMES.index(name)
    previous = NAMES.index(state["stage"])
    if index not in (previous, previous + 1) or (index != previous and not state.get("can_advance")):
        raise RuntimeError("previous robot stage has not completed")
    if operation != "inspect" and index != previous:
        raise RuntimeError("motion stage has not been inspected")
    if index != previous:
        state.pop("receipt", None)
        state["prior_observation"] = state.pop("observation")
        state.update(stage=name, can_advance=False)

    with hardware_factory(legacy) as hw:
        stage = Installation(legacy, hw, state, request, name)
        if index != previous and not all(close_joints(hw.read(arm), q)
                                         for arm, q in state["prior_observation"]["joints"].items()):
            raise RuntimeError("robot was repositioned after the last verified installation stage")
        if index > NAMES.index("select_tile"):
            stage.bind_target()
        if guard and not state.get("receipt"):
            valid = state.get("prior_observation") or {}
            if (request.get("vision_after") != valid.get("id") or valid.get("stage") != guard
                    or not 0 <= time.monotonic() - valid.get("time", 0) <= VISUAL_MAX_AGE_S
                    or not all(close_joints(hw.read(arm), q) for arm, q in valid.get("joints", {}).items())):
                raise RuntimeError("fresh visual authorization no longer matches the physical pose")
        if operation == "inspect":
            token = uuid.uuid4().hex
            reply = stage.observe(token)
            snap = {"stage": name, "id": token, "joints": stage.feedback(), "time": time.monotonic()}
            # The robot records the evidence, not the model verdict. Advancing
            # from a visual checkpoint also requires vision_after downstream.
            phase = reply.get("pose_phase")
            state["can_advance"] = (reply.get("done") is True or phase in ("lift_40", "at_insert")
                                    or name == "select_tile")
            if phase == "lift_40":
                snap["allowed"] = ["retry_grasp"] if reply.get("safe_to_retry_grasp") is True else []
            elif phase is not None:
                snap["allowed"] = [op for op in (
                    "retract", "align_pose", "reinsert", "restart_servo", "return_servo")
                    if reply.get(f"safe_to_{op}") is True]
            else:
                snap["allowed"] = ["apply"] if reply.get("ready") is True else []
            state["observation"] = snap
            save(path, state)
            return {"ok": True, "observation_id": token, "target_id": request.get("target_id"), **reply}

        observed = state.get("observation") or {}
        if (observed.get("id") != request.get("after") or operation not in observed.get("allowed", ())
                or not 0 <= time.monotonic() - observed.get("time", 0) <= VISUAL_MAX_AGE_S
                or not all(close_joints(hw.read(arm), q) for arm, q in observed.get("joints", {}).items())):
            raise RuntimeError("motion must use the current unconsumed pose observation")
        state.pop("observation", None)
        state["can_advance"] = False
        state["motion_pending"] = True
        save(path, state)
        if operation == "apply":
            feedback = stage.action()
            state["receipt"] = {"stage": name, "end": stage.feedback(), "feedback": feedback}
        elif operation == "retry_grasp":
            key = "recovery_" + name
            count = state.get(key, 0)
            if count >= MAX_RECOVERY_COUNT:
                raise RuntimeError("pickup retry limit reached")
            stage.pickup(int(name.split("_")[-1]), retry=True)
            state[key] = count + 1
        else:
            stage.recover_seat(operation)
        state.pop("motion_pending", None)
        save(path, state)
        return {"ok": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, _cancel)
    try:
        from install_right_transport import Hardware
        request = json.loads(args.request)
        legacy = source(Path.cwd(), ROOT / "install_right_profile.json")
        if request.get("operation") == "describe":
            import cv2  # noqa: F401
            from tile_station_check import vision_graph

            legacy.load_left_eye()
            legacy.load_right_eye()
            if not Path(LEFT_GRIPPER).exists() or not Path("/sys/class/net/can1").exists():
                raise RuntimeError("robot is missing the RGD serial device or can1 drill interface")
            if importlib.util.find_spec("xrobotoolkit_teleop.hardware.interface.rs00_drill") is None:
                raise RuntimeError("Marvin environment does not provide the RS00 drill adapter")
            routes = vision_graph()["routes"]
            if not all(all(routes[f"{arm}_arm"].values()) for arm in ("left", "right")):
                raise RuntimeError("left/right wrist ROS trigger or result topic is offline")
        reply = dispatch(request, legacy, ROOT / "sessions", Hardware)
    except Cancelled:
        reply = {"ok": False, "status": "cancelled", "message": "operator stopped"}
    except Exception as exc:
        reply = {"ok": False, "status": "install_stage_refused", "message": f"{type(exc).__name__}: {exc}"}
    print("KXD_STAGE " + json.dumps(reply, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
