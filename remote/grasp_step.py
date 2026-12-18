#!/usr/bin/env python3
"""Run one taught grasp_drill segment, then release the only UDP socket.

The next step starts from the joints the arm is actually at. Left-arm steps
are separate from the right-arm approach, so the brain can wait at point 3
for the head camera before the tray moves.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

TELEOP = Path("/home/ubuntu/marvin/XRoboToolkit/XRoboToolkit-Teleop-Sample-Python")
HARDWARE = TELEOP / "scripts" / "hardware"
sys.path.insert(0, str(TELEOP))
sys.path.insert(0, str(HARDWARE))

import grasp_drill as drill  # noqa: E402
from xrobotoolkit_teleop.hardware.interface.marvin import MarvinInterface  # noqa: E402
from xrobotoolkit_teleop.hardware.marvin_teaching import interpolate, segment_duration  # noqa: E402
from xrobotoolkit_teleop.utils.marvin_model import build_marvin_urdf, default_sdk_root, joint_limits  # noqa: E402


def _rows(name: str):
    approach = drill.coarse_segments()["upper_approach"]
    table = {
        "right_approach": approach,
        "left_tray": list(drill.LEFT_CARRY_DEG),
        "left_return": list(drill.LEFT_RETURN_DEG),
    }
    if name == "upper_face":
        return [drill.UPPER_STANDOFF_DEG]
    if name == "upper_insert":
        return [drill.UPPER_SEATED_DEG]
    if name == "upper_exit":
        return list(drill.UPPER_RETREAT_DEG)
    if name == "lower_face":
        return [drill.LOWER_STANDOFF_DEG]
    if name == "lower_insert":
        return [drill.LOWER_SEATED_DEG]
    if name == "right_return":
        return drill.coarse_segments()["return"]
    return table[name]


def targets_for(step_id: str):
    """Return arm, one waypoint in degrees, and the joint-speed scale."""
    if step_id.startswith("right_approach_"):
        index = int(step_id.rsplit("_", 1)[1])
        scale = 2.0 if index in drill.APPROACH_DOUBLE_SPEED_POINTS else 1.0
        return "right", _rows("right_approach")[index - 1], scale
    if step_id.startswith("left_tray_"):
        index = int(step_id.rsplit("_", 1)[1])
        return "left", _rows("left_tray")[index - 1], 1.0
    if step_id.startswith("left_return_"):
        index = int(step_id.rsplit("_", 1)[1])
        return "left", _rows("left_return")[index - 1], 1.0
    if step_id.startswith("right_return_"):
        index = int(step_id.rsplit("_", 1)[1])
        return "right", _rows("right_return")[index - 1], 1.0
    singles = {
        "upper_face": ("right", _rows("upper_face")[0], 1.0),
        "upper_insert": ("right", _rows("upper_insert")[0], 1.0),
        "upper_exit": ("right", _rows("upper_exit")[0], 1.0),
        "lower_face": ("right", _rows("lower_face")[0], 1.0),
        "lower_insert": ("right", _rows("lower_insert")[0], 1.0),
    }
    if step_id not in singles:
        raise KeyError(step_id)
    return singles[step_id]


def move_once(interface, current, target, mask, speed_deg_s, acceleration, minimum, period):
    duration = segment_duration(current, target, speed_deg_s, acceleration, minimum)
    limiter = interface.limiter
    saved_speed, saved_acceleration = limiter.speed, limiter.acceleration
    limiter.speed = np.deg2rad(speed_deg_s)
    limiter.acceleration = np.deg2rad(acceleration)
    begin = time.monotonic()
    settled = None
    spans = [slice(0, 7)] if np.any(mask[:7]) else []
    if np.any(mask[7:]):
        spans.append(slice(7, 14))
    try:
        while True:
            now = time.monotonic()
            interface.submit(interpolate(current, target, (now - begin) / duration), mask)
            feedback = interface.feedback()
            error = max(float(np.max(np.abs(feedback[span] - target[span]))) for span in spans)
            if now - begin >= duration and error <= np.deg2rad(0.5):
                settled = now if settled is None else settled
                if now - settled >= 0.5:
                    return feedback
            else:
                settled = None
            if now - begin > duration + 10.0:
                raise RuntimeError("segment did not settle")
            time.sleep(max(0.0, period - (time.monotonic() - now)))
    finally:
        limiter.speed, limiter.acceleration = saved_speed, saved_acceleration


def run_step(step_id: str, execute: bool, allow_large: bool, robot_ip: str) -> int:
    if step_id == "upper_loosen" or step_id == "lower_loosen":
        return _spin(step_id, execute, robot_ip)
    arm, waypoint_deg, speed_scale = targets_for(step_id)
    directory, urdf = build_marvin_urdf()
    with directory:
        lower, upper = joint_limits(urdf)
    interface = MarvinInterface(
        default_sdk_root(), robot_ip, lower, upper, enable_motion=False,
        control_rate_hz=50, speed_ratio=10, speed_deg_s=10, acceleration_deg_s2=20,
        max_tracking_error_deg=8.0, timeout_sec=1.0,
    )
    try:
        current = interface.start()
        target = current.copy()
        span = slice(0, 7) if arm == "left" else slice(7, 14)
        target[span] = np.deg2rad(np.asarray(waypoint_deg, dtype=float))
        delta = float(np.rad2deg(np.max(np.abs(target[span] - current[span]))))
        print(json.dumps({
            "step": step_id,
            "arm": arm,
            "delta_deg": round(delta, 2),
            "execute": execute,
        }, ensure_ascii=False), flush=True)
        if delta > 40.0 and not allow_large:
            print("STEP_REFUSED segment is over 40 deg; pass --allow-large-move", flush=True)
            return 2
        if not execute:
            print("STEP_PLAN", flush=True)
            return 0
        if hasattr(interface, "begin_motion"):
            interface.submit(current, np.zeros(14, dtype=bool))
            current = interface.begin_motion()
        mask = drill.left_arm_mask() if arm == "left" else drill.right_arm_mask()
        speed = min(20.0, 10.0 * drill.TRAJECTORY_SPEED_SCALE * speed_scale)
        if arm == "left":
            speed = min(speed, drill.LEFT_SPEED_DEG_S)
        move_once(interface, current, target, mask, speed, 20.0, 0.8, 0.02)
        if step_id == "left_tray_6":
            print("左夹爪应在这一步闭合，之后保持闭合。", flush=True)
        print("STEP_OK", flush=True)
        return 0
    finally:
        interface.close()


def _spin(step_id: str, execute: bool, robot_ip: str) -> int:
    """Hold the arm on one UDP session while the drill turns, then release both."""
    print(json.dumps({"step": step_id, "kind": "drill", "execute": execute}, ensure_ascii=False), flush=True)
    if not execute:
        print("STEP_PLAN", flush=True)
        return 0
    directory, urdf = build_marvin_urdf()
    with directory:
        lower, upper = joint_limits(urdf)
    interface = MarvinInterface(
        default_sdk_root(), robot_ip, lower, upper, enable_motion=False,
        control_rate_hz=50, speed_ratio=10, speed_deg_s=10, acceleration_deg_s2=20,
        timeout_sec=1.0,
    )
    motor = None
    try:
        current = interface.start()
        if hasattr(interface, "begin_motion"):
            interface.submit(current, np.zeros(14, dtype=bool))
            current = interface.begin_motion()
        from xrobotoolkit_teleop.hardware.interface.rs00_drill import Rs00Drill

        motor = Rs00Drill("can1", 127, 5.0)
        motor.forward = True
        motor.open()
        motor._start()
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            interface.submit(current, drill.right_arm_mask())
            interface.feedback()
            time.sleep(0.02)
        motor.stop()
        print("STEP_OK", flush=True)
        return 0
    finally:
        if motor is not None:
            try:
                motor.stop()
                motor.close()
            except Exception:
                pass
        interface.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--run", default="")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--allow-large-move", action="store_true")
    parser.add_argument("--robot-ip", default="192.168.1.190")
    args = parser.parse_args()
    if args.list:
        print("right_approach_1..8, left_tray_1..12, upper_face, upper_insert, upper_loosen,")
        print("upper_exit, lower_face, lower_insert, lower_loosen, lower_exit,")
        print("right_return_1..3, left_return_1..2")
        return 0
    if not args.run:
        parser.error("pass --list or --run STEP")
    return run_step(args.run, args.execute, args.allow_large_move, args.robot_ip)


if __name__ == "__main__":
    raise SystemExit(main())
