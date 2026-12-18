import base64
import math
import sys
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

from kxd_ops.staged_tile import build_process, required_operations
from kxd_ops.runtime import Runtime


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "remote"))
import install_right_driver as driver
from install_right_geometry import (
    adjust_clearance, align_command, align_tool, m6s_lite_right_from_left, unique_match,
)


def test_real_driver_matches_every_workstation_stage_in_order():
    process = build_process(install_right=True)
    declared = driver.dispatch({"operation": "describe"}, None, None, None)["stages"]
    assert declared == required_operations(process)
    assert list(declared) == [stage["id"] for stage in process["stages"]]
    for stage in process["stages"]:
        arm, _, guard = driver.STAGES[stage["id"].removeprefix(driver.PREFIX)]
        assert arm == stage["arm"]
        assert (driver.PREFIX + guard if guard else None) == stage["params"].get("guarded_by")


def test_driver_rejects_skipped_stages_and_replayed_motion(tmp_path, monkeypatch):
    class Hardware:
        measured = [0.] * 7

        def __init__(self, _legacy):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def read(self, _arm):
            return self.measured

    calls = []

    def action(stage):
        calls.append(stage.name)

    monkeypatch.setattr(driver.Installation, "action", action)
    req = {"run_id": "a" * 32, "arm": "left", "tile_index": None}

    def dispatch(stage, op, **extra):
        return driver.dispatch({**req, **extra, "operation": op, "stage_id": driver.PREFIX + stage},
                               None, tmp_path, Hardware)

    with pytest.raises(RuntimeError, match="previous"):
        dispatch("pick_4_lift_40", "inspect")
    first = dispatch("point_1", "inspect")
    with pytest.raises(RuntimeError, match="unconsumed"):
        dispatch("point_1", "apply", after="not-the-latest-frame")
    dispatch("point_1", "apply", after=first["observation_id"])
    with pytest.raises(RuntimeError, match="unconsumed"):
        dispatch("point_1", "apply", after=first["observation_id"])
    assert dispatch("point_1", "inspect")["done"] is True
    assert calls == ["point_1"]


def test_cancelled_motion_cannot_be_resumed_by_reissuing_inspect(tmp_path, monkeypatch):
    class Hardware:
        def __init__(self, _legacy):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def read(self, _arm):
            return [0.] * 7

    def action(_stage):
        raise driver.Cancelled()

    monkeypatch.setattr(driver.Installation, "action", action)
    req = {"run_id": "b" * 32, "stage_id": "right_install_point_1", "arm": "left", "tile_index": None}
    first = driver.dispatch({**req, "operation": "inspect"}, None, tmp_path, Hardware)
    with pytest.raises(driver.Cancelled):
        driver.dispatch({**req, "operation": "apply", "after": first["observation_id"]}, None, tmp_path, Hardware)
    with pytest.raises(RuntimeError, match="verified end"):
        driver.dispatch({**req, "operation": "inspect"}, None, tmp_path, Hardware)


def test_matching_uses_pose_of_both_holes_even_when_camera_order_changes():
    def tile(x):
        upper = np.eye(4)
        lower = np.eye(4)
        upper[:3, 3] = [x, 0, 0]
        lower[:3, 3] = [x, 0.1, 0]
        return {"upper": upper, "lower": lower}

    selected, neighbor = tile(0.1), tile(0.4)
    assert unique_match(tile(0.102), [neighbor, selected]) is selected
    with pytest.raises(RuntimeError, match="unambiguously"):
        unique_match(tile(0.1), [tile(0.103), tile(0.105)])

    # Real M6S-Lite recorded tile 4 (left base) -> right camera T3 among 5 candidates.
    def pair(u, l):
        up, lo = np.eye(4), np.eye(4)
        up[:3, 3], lo[:3, 3] = np.asarray(u) / 1000.0, np.asarray(l) / 1000.0
        return {"upper": up, "lower": lo}

    t_r_l = m6s_lite_right_from_left()
    left_4 = pair([592.3, 84.4, -100.4], [576.1, 131.7, -99.7])
    ref = {role: t_r_l @ pose for role, pose in left_4.items()}
    right_t1 = pair([602.9, -86.6, -111.6], [586.7, -133.9, -111.6])
    right_t2 = pair([600.2, -87.1, -52.4], [583.8, -134.1, -52.4])
    right_t3 = pair([599.3, -87.8, 5.4], [581.9, -134.7, 4.8])
    right_t5 = pair([570.9, -182.1, -113.2], [554.8, -229.5, -113.2])
    right_t6 = pair([571.4, -184.0, -55.8], [555.2, -231.0, -55.8])
    assert unique_match(ref, [right_t1, right_t2, right_t3, right_t5, right_t6]) is right_t3


def _align_payload(**updates):
    payload = {
        "mode": "align", "ok": True, "stable": True, "converged": False,
        "err_screw_frame": {"lateral_mm": 4.37, "angle_deg": 2.86, "gap_mm": 30.0},
        "delta_screw_frame": {
            "xyz_m": [0.00437, 0.0, 0.01],
            "xyz_with_step_m": [0.00437, 0.0, 0.008],
            "rotvec_rad": [math.radians(2.86), 0.0, 0.0],
        },
    }
    payload.update(updates)
    return payload


def test_align_command_caps_one_step_and_never_backs_out():
    action, detail = align_command(_align_payload(), advance=False, seat_gap_mm=25)
    assert action == "move"
    xyz, rot, scaled, *_rest = detail
    assert scaled and abs(xyz[0] - 0.004) < 1e-9 and xyz[2] == 0
    assert abs(math.degrees(rot[0]) - 2.86) < 1e-6
    seated = _align_payload(converged=True)
    seated["err_screw_frame"] = {"lateral_mm": 0.1, "angle_deg": 0.1, "gap_mm": 25.0}
    assert align_command(seated, advance=True, seat_gap_mm=25)[0] == "done"
    closing = _align_payload(converged=True)
    closing["err_screw_frame"] = {"lateral_mm": 0.1, "angle_deg": 0.1, "gap_mm": 30.0}
    action, detail = align_command(closing, advance=True, seat_gap_mm=25)
    assert action == "move" and detail[0][2] > 0
    shaky = _align_payload(ok=False, stable=False, error="帧间不稳")
    assert align_command(shaky, seat_gap_mm=25)[0] == "retry"
    wide = _align_payload()
    wide["err_screw_frame"] = {"lateral_mm": 12.1, "angle_deg": 1.0, "gap_mm": 4.0}
    assert align_command(wide, seat_gap_mm=25)[0] == "abort"


def test_repair_does_not_add_axial_travel_and_drill_axis_rotation_is_guarded():
    cleared = np.eye(4)
    desired = np.eye(4)
    desired[:3, 3] = [0.004, 0, 0.003]
    repair, mm, deg = adjust_clearance(cleared, desired, [0, 0, 1], cleared)
    assert mm == 2 and deg == 0
    np.testing.assert_allclose(repair[:3, 3], [0.002, 0, 0])
    with pytest.raises(RuntimeError, match="inward axis"):
        align_tool(np.eye(3), [0, 0, -1])


def test_right_drill_approach_keeps_facing_orientation_via_flange_for_drill():
    facing = np.eye(4)
    facing[:3, 3] = [0.4, 0.0, 0.2]
    hole = np.eye(4)
    hole[:3, 3] = [0.45, 0.02, 0.15]
    tip = np.array([0.003, 0.006, 0.154])
    calls = []

    class Arm:
        def flange(self, _arm):
            return facing.copy()

    class Src:
        UPPER_DRILL_OUTSIDE_M = 0.017
        DRILL_OUTSIDE_M = 0.018
        DRILL_TIP_IN_FLANGE_M = tip

        def adjust_right_upper_hole(self, pose):
            return np.asarray(pose, dtype=float)

        def flange_for_drill(self, facing_flange, hole_point, outside_m=0.018):
            calls.append(float(outside_m))
            flange = np.asarray(facing_flange, dtype=float)
            tip_vec = np.asarray(self.DRILL_TIP_IN_FLANGE_M, dtype=float)
            axis = flange[:3, :3] @ tip_vec
            axis = axis / np.linalg.norm(axis)
            point = flange[:3, 3] + flange[:3, :3] @ tip_vec
            hole_xyz = np.asarray(hole_point, dtype=float).reshape(3)
            if float((hole_xyz - point) @ axis) < 0.0:
                axis = -axis
            tip_at = hole_xyz - float(outside_m) * axis
            goal = np.array(flange, copy=True)
            goal[:3, 3] = tip_at - flange[:3, :3] @ tip_vec
            return goal

    src = Src()
    stage = driver.Installation(src, Arm(), {}, {"hole": "upper"}, "approach_drill_upper")
    desired, _hole = stage.target_pose("right", hole)
    expected = src.flange_for_drill(facing, hole[:3, 3], 0.017)
    assert calls == [0.017, 0.017]
    np.testing.assert_allclose(desired[:3, :3], facing[:3, :3])
    np.testing.assert_allclose(desired, expected)


def test_full_runtime_dispatches_grab_prethread_and_drill_in_physical_order(tmp_path, monkeypatch):
    executed = []
    stage_observations = []
    jpeg = base64.b64encode(b"\xff\xd8fixture-frame\xff\xd9").decode()
    process = build_process(install_right=True)
    real_observe = driver.Installation.observe

    class Hardware:
        def __init__(self, _legacy):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def read(self, _arm):
            return [0.] * 7

        def move(self, arm, _point):
            executed.append(("move", arm))

        def move_both(self, _left, _right):
            executed.append(("move", "both"))

        def grip_status(self):
            return {"rotation_deg": 4}

        def grip(self, opening, rotation=None):
            executed.append(("grip", opening, rotation))

        def line(self, arm, _pose, speed_mm_s=5, max_mm=45.0, ceiling_mm=80.0):
            executed.append(("line", arm))

        def flange(self, _arm):
            return np.eye(4)

        def spin_feed_absolute(self, degrees, _opening, feed_pose=None, speed_mm_s=0.5, pause_s=1.0):
            assert degrees == 4800 and abs(feed_pose[2, 3] - 0.007) < 1e-6
            executed.append(("spin", degrees))

        def tighten_drill(self):
            executed.append(("drill",))

    src = SimpleNamespace(LEFT_SOLO_DEG=np.zeros((26, 7)), RIGHT_RETURN_DEG=np.zeros(7),
                          RETURN_BEFORE_22_DEG=np.zeros(7),
                          TILE_RETREAT_DEG=np.zeros(7), LEFT_LOWER_FACE_DEG=np.zeros(7),
                          SCREW4_POST_GRASP_OPENING=466, SCREW1_POST_GRASP_OPENING=489,
                          INSERT_SPIN_FEED_M=0.007, SPIN_FEED_SEC=1.8, TILE_SPIN_DEG=4800,
                          TILE_OPEN_PAUSE_SEC=1.0,
                          UPPER_FACE_DEG=np.zeros(7), LOWER_FACE_DEG=np.zeros(7),
                          SCREW_LOOK_INDEX=23,
                          flange_from_joints=lambda _kine, _q: np.eye(4),
                          load_left_kine=lambda _root: object(),
                          default_sdk_root=lambda: Path("."))

    def observe(stage, token):
        stage_observations.append(stage.name)
        name = stage.name
        if name.startswith("verify_grasp_") or name.startswith(("seat_screw_", "seat_drill_")):
            grasp = name.startswith("verify_grasp_")
            return {"camera": stage.arm, "fresh_frame": True, "at_rest": True, "target_locked": True,
                    "tile_index": stage.req["tile_index"], "hole": stage.hole, "at_lift_40": grasp,
                    "screw": stage.req.get("screw"), "pose_phase": "lift_40" if grasp else "at_insert",
                    "inserted": name.startswith("seat_screw_"),
                    "screw_held": True if grasp else None,
                    "grasp_score": 0.95 if grasp else None,
                    "frame_number": len(stage_observations), "jpeg_b64": jpeg,
                    "calibrated_geometry": True, "geometry": {
                        "target_axis_inward_base": [0, 0, 1], "tool_axis_inward_base": [0, 0, 1],
                        "target_point_base_mm": [0, 0, 0], "tip_point_base_mm": [0, 0, 0],
                    }}
        if name.startswith("locate_screw_"):
            return {"done": True}
        if name == "select_tile":
            target = {"index": 2, "pair": {"upper": np.eye(4).tolist(), "lower": np.eye(4).tolist()}}
            stage.state["candidates"] = {"observation": token, "targets": {"fixture": target}}
            return {"camera": "left", "fresh_frame": True, "at_rest": True, "annotated_jpeg_b64": jpeg,
                    "candidates": [{"index": 2, "target_id": "fixture"}]}
        return real_observe(stage, token)

    def pickup(stage, num, retry=False):
        executed.append(("grab", num, retry))

    def insert(stage):
        stage.state[stage.contact_key()] = {
            "axis": [0, 0, 1], "hole": np.eye(4).tolist(), "thread_feed_m": 0.007,
        }
        executed.append(("insert", stage.arm, stage.hole))

    monkeypatch.setattr(driver.Installation, "observe", observe)
    monkeypatch.setattr(driver.Installation, "pickup", pickup)
    monkeypatch.setattr(driver.Installation, "insert", insert)
    monkeypatch.setattr(driver.Installation, "play_taught_point",
                        lambda stage, index: executed.append(("taught", index)))
    monkeypatch.setattr(driver.Installation, "look_left", lambda _: None)
    monkeypatch.setattr(driver.Installation, "face_left", lambda _: None)
    monkeypatch.setattr(driver.Installation, "match_stage",
                        lambda _, arm: {"camera": arm, "target_matched": True, "fresh_frame": True, "done": True})

    class Port:
        station = {}

        def tile_stage(self, request):
            return driver.dispatch(request, src, tmp_path, Hardware)

    brain = SimpleNamespace(complete=lambda *args: {"verdict": "confirmed", "confidence": 0.99})
    result = Runtime({"allow_motion": True}, process, mode="execute", station_port=Port(),
                     choose_tile=lambda candidates, preview: 2, image_brain=brain).run("现场选砖")
    assert result["outcome"] == "completed", [
        (r.subtask_id, r.status, r.message) for r in result["reports"] if r.status != "ok"]
    relevant = [row for row in executed if row[0] in ("grab", "insert", "spin", "drill")]
    assert relevant == [
        ("grab", 4, False), ("insert", "left", "upper"), ("spin", 4800), ("insert", "right", "upper"), ("drill",),
        ("grab", 1, False), ("insert", "left", "lower"), ("spin", 4800), ("insert", "right", "lower"), ("drill",),
    ]


def test_visual_servo_failure_returns_to_the_call_pose():
    origin = np.eye(4)
    origin[0, 3] = 0.02
    drifted = np.eye(4)
    drifted[0, 3] = 0.04

    class Arm:
        def __init__(self):
            self.pose = drifted.copy()

        def line(self, arm, pose, speed_mm_s=5.0, max_mm=45.0, ceiling_mm=80.0):
            assert arm == "left" and speed_mm_s == 5.0
            assert max_mm == ceiling_mm == 130
            assert np.allclose(pose, origin)
            self.pose = origin.copy()

        def flange(self, _arm):
            return self.pose.copy()

    stage = driver.Installation(SimpleNamespace(ALIGN_VEL_MM_S=5.0, ALIGN_MAX_STEPS=12), Arm(),
                                {}, {"hole": "lower"}, "seat_screw_lower")
    contact = {"phase": "outside", "pose": drifted.tolist(), "servo_pose": origin.tolist(),
               "servo_restarts": 0, "adjustments": 4, "unstable": 1, "align_phase": "depth"}
    stage.recover_left_align("restart_servo", contact, "outside", drifted)
    assert contact["servo_restarts"] == 1
    assert contact["align_phase"] == "axis" and contact["adjustments"] == 0
    assert np.allclose(contact["pose"], origin)
    stage.recover_left_align("restart_servo", contact, "outside", origin)
    with pytest.raises(RuntimeError, match="restart limit"):
        stage.recover_left_align("restart_servo", contact, "outside", origin)
    stage.recover_left_align("return_servo", contact, "outside", origin)
    assert contact["servo_restarts"] == 2


def test_left_align_frame_at_insert_skips_occluded_camera():
    pose = np.eye(4)

    class Arm:
        def flange(self, _arm):
            return pose.copy()

    state = {
        "contact_left_upper": {
            "phase": "at_insert", "pose": pose.tolist(), "inserted": True,
            "last_frame_number": 999,
        }
    }
    stage = driver.Installation(SimpleNamespace(), Arm(), state,
                                {"hole": "upper", "tile_index": 4}, "seat_screw_upper")

    def fail_camera(_advance):
        raise AssertionError("should not capture blocked wrist camera at_insert")

    stage.watch_align = fail_camera
    frame = stage.left_align_frame()
    assert frame["pose_phase"] == "at_insert"
    assert frame["inserted"] is True
    assert frame["screw"] == 4
    assert frame["frame_number"] > 999
    assert "jpeg_b64" not in frame


def test_point_23_homes_gripper_to_4_deg_even_after_4800_spin():
    events = []

    class Arm:
        def move(self, arm, _q):
            events.append(("move", arm))

        def grip_status(self):
            return {"rotation_deg": 4800}

        def grip(self, opening, rotation=None):
            events.append(("grip", opening, rotation))

        def flange(self, _arm):
            return np.eye(4)

        def read(self, _arm):
            return np.zeros(7)

    src = SimpleNamespace(
        LEFT_SOLO_DEG=np.zeros((26, 7)),
        LEFT_SOLO_GRIP=[None] * 22 + [(4, 1000)] + [(4, 1000)] * 3,
        RIGHT_DEG=[None] * 26,
        SCREW_LOOK_INDEX=23, POINT4_INDEX=4, LINE_TO_INDEX=5,
        POINT6_INDEX=6, POINT9_INDEX=9, LINE_67_INDEX=10,
        POINT6_LIFT_M=0.003, POINT7_LIFT_M=0.05, POINT47_VEL_MM_S=10.0,
        POINT5_PAUSE_SEC=0.0, POINT5_AFTER_OPENING=920, POINT5_MIN_OPENING=846,
        load_left_kine=lambda _root: object(),
        default_sdk_root=lambda: Path("."),
    )
    stage = driver.Installation(src, Arm(), {}, {}, "point_23")
    stage.action()
    assert events == [("move", "left"), ("grip", 1000, 4)]


def test_taught_grip_keeps_absolute_minus_one_rotation():
    events = []

    class Arm:
        def grip(self, opening, rotation=None):
            events.append(("grip", opening, rotation))

        def grip_status(self):
            raise AssertionError("set_grip must not remap taught rotation=-1")

    stage = driver.Installation(SimpleNamespace(), Arm(), {}, {}, "point_13")
    stage.apply_taught_grip((-1, 886))
    assert events == [("grip", 886, -1)]


def test_install_right_process_starts_at_point_1():
    process = build_process(install_right=True)
    assert process["stages"][0]["id"] == "right_install_point_1"
    assert process["stages"][22]["id"] == "right_install_point_23"
    assert list(driver.STAGES)[:23] == [f"point_{n}" for n in range(1, 24)]


def test_retreat_left_exits_along_hole_axis_then_moves_to_facing():
    start = np.eye(4)
    start[:3, 3] = [0.50, 0.10, -0.10]
    hole = np.eye(4)
    hole[:3, 3] = [0.50, 0.10, -0.10]  # hole +Z = world +Z (into tile)
    facing = np.eye(4)
    facing[:3, 3] = [0.50, 0.10, -0.16]  # 60 mm outward along -Z (facing)
    events = []

    class Arm:
        pose = start.copy()

        def grip(self, opening, rotation=None):
            events.append(("grip", opening, rotation))

        def grip_status(self):
            return {"rotation_deg": 4}

        def flange(self, _arm):
            return self.pose.copy()

        def line(self, arm, pose, speed_mm_s=5.0, max_mm=45.0, ceiling_mm=80.0):
            delta = np.asarray(pose[:3, 3] - self.pose[:3, 3], dtype=float)
            events.append(("line", round(float(delta[0]), 4), round(float(delta[2]), 4)))
            self.pose = np.asarray(pose, dtype=float).copy()

        def move(self, arm, q):
            events.append(("move", list(q)))
            self.pose = facing.copy()

        def read(self, _arm):
            return np.zeros(7)

    class Src:
        TILE_RETREAT_DEG = np.zeros(7)
        LEFT_LOWER_FACE_DEG = np.zeros(7)
        LINE_VEL_MM_S = 3.0

        def flange_from_joints(self, _kine, _q):
            return facing.copy()

        def shift_flange_along_hole_red(self, flange, hole_pose, distance_m):
            raise AssertionError("retreat must not shift along the red arrow")

        def load_left_kine(self, _root):
            return object()

        def default_sdk_root(self):
            return Path(".")

    arm = Arm()
    stage = driver.Installation(Src(), arm, {
        "contact_left_upper": {
            "phase": "at_insert", "pose": start.tolist(), "hole": hole.tolist(),
            "axis": [0.0, 0.0, 1.0], "thread_feed_m": 0.036, "inserted": True,
        }
    }, {"hole": "upper"}, "retreat_left_upper")
    stage.kinematics = lambda _arm: object()
    stage.retreat_left_after_screw()
    # First leave the hole on -Z (outward); no +X red travel.
    assert ("line", 0.0, -0.06) in events
    assert ("move", list(Src.TILE_RETREAT_DEG)) in events
    assert all(e[0] != "goto" for e in events)

