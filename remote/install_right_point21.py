#!/usr/bin/env python3
"""Commission only the reviewed first left-arm pose. Never starts the legacy program."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import signal
import tempfile
import time
import uuid
from pathlib import Path


HERE = Path(__file__).resolve().parent
STAGE = "right_install_point_23"
CONTROLLER_IP = "192.168.1.190"
LEFT_GRIPPER = "/dev/serial/by-id/usb-FTDI_FT232R_USB_UART_BG02Q6HZ-if00-port0"
MAX_TRAVEL_DEG = 20.0
MAX_SPEED_DEG_S = 5.0
MAX_ACCEL_DEG_S2 = 10.0
STEP_S = 0.02
PARK_ERROR_DEG = 0.5
LEASE_AGE_S = 20.0


class Cancelled(BaseException):
    pass


def _cancel(*_):
    raise Cancelled("operator stopped")


def deviation(a, b) -> float:
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def joints(values) -> tuple[float, ...]:
    result = tuple(float(v) for v in values)
    if len(result) != 7 or not all(math.isfinite(v) for v in result):
        raise RuntimeError("expected seven finite feedback joints")
    return result


def load_profile(root: Path, profile_path: Path):
    profile = json.loads(profile_path.read_text())
    source = root / "scripts" / "hardware" / "play_left_arm_right.py"
    if profile["source"] != source.name or hashlib.sha256(source.read_bytes()).hexdigest() != profile["source_sha256"]:
        raise RuntimeError("installed legacy source differs from the audited profile")
    pose = profile["numbered_points"][str(profile["start_point"])]
    if pose["left_grip"] != [4, 1000] or pose["right_deg"] is not None:
        raise RuntimeError("the start point no longer matches the commissioned arm/gripper state")
    return joints(pose["left_deg"])


class Station:
    def __init__(self):
        # These imports are deliberately deferred: describe does not open any device.
        from xrobotoolkit_teleop.hardware.interface.rgd_serial import RgdSerial
        from xrobotoolkit_teleop.utils.marvin_model import build_marvin_urdf, default_sdk_root, joint_limits

        self.gripper_class = RgdSerial
        directory, urdf = build_marvin_urdf()
        with directory:
            low, high = joint_limits(urdf)
        self.low = joints(math.degrees(x) for x in low[:7])
        self.high = joints(math.degrees(x) for x in high[:7])
        spec = importlib.util.spec_from_file_location("kxd_point21_sdk", default_sdk_root() / "SDK_PYTHON/fx_robot.py")
        sdk = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sdk)
        self.robot, self.dcss = sdk.Marvin_Robot(), sdk.DCSS()
        self.connected = False
        self.commanded = False
        self.frame = None

    def __enter__(self):
        if not self.robot.connect(CONTROLLER_IP):
            raise RuntimeError("cannot connect to controller; check the single UDP owner")
        self.connected = True
        try:
            if hasattr(self.robot, "local_log_switch"):
                self.robot.local_log_switch("0")
            self.robot.clear_set()
            if not self.robot.send_cmd():
                raise RuntimeError("controller feedback handshake failed")
        except BaseException:
            self.robot.release_robot()
            self.connected = False
            raise
        return self

    def __exit__(self, _typ, _value, _tb):
        # No reset/disable of the right arm. On interrupted motion, hold the
        # measured left joints before closing the session, if feedback is fresh.
        try:
            if self.commanded and _typ is not None:
                try:
                    q, _, mode = self.read()
                    if mode == 1:
                        self.send(q)
                except Exception:
                    pass
        finally:
            if self.connected:
                self.robot.release_robot()
                self.connected = False

    def read(self):
        deadline = time.monotonic() + 0.8
        while time.monotonic() < deadline:
            data = self.robot.subscribe(self.dcss)
            if not data:
                time.sleep(0.005)
                continue
            output, state = data["outputs"][0], data["states"][0]
            frame = output["frame_serial"]
            if frame not in (0, self.frame):
                self.frame = frame
                if state["err_code"] or state["cur_state"] not in (0, 1):
                    raise RuntimeError("left arm reported a fault or is not in idle/position mode")
                return joints(output["fb_joint_pos"]), joints(output["fb_joint_vel"]), state["cur_state"]
            time.sleep(0.005)
        raise RuntimeError("controller feedback is not advancing")

    def send(self, q, *, velocity=False, enable=False):
        self.robot.clear_set()
        if velocity:
            self.robot.set_vel_acc("A", 5, 5)
        self.robot.set_joint_cmd_pose("A", list(q))
        if enable:
            self.robot.set_state("A", 1)
        if not self.robot.send_cmd():
            raise RuntimeError("left-arm command send failed")

    def check_gripper(self):
        # The commissioning segment does not operate the gripper.
        gripper = self.gripper_class(LEFT_GRIPPER)
        try:
            status = gripper.status()
        finally:
            gripper.close()
        if not (status["active"] and not status["fault"] and abs(status["rotation_deg"] - 4) <= 6
                and abs(status["position"] - 1000) <= 25):
            raise RuntimeError("commissioning requires an empty, open gripper already at the point-21 rotation")

    def checked_state(self, target):
        self.check_gripper()
        self.read()  # Discard the first packet; the decision needs an advancing frame.
        q, dq, mode = self.read()
        if max(map(abs, dq)) > PARK_ERROR_DEG:
            raise RuntimeError("left arm is not stationary")
        for sample in (q, target):
            if not all(lo <= x <= hi for lo, x, hi in zip(self.low, sample, self.high, strict=True)) or abs(sample[5]) > 60:
                raise RuntimeError("left arm violates the URDF or J6 limit")
        if deviation(q, target) > MAX_TRAVEL_DEG:
            raise RuntimeError("point 21 is more than 20 degrees away on at least one joint")
        return q, mode

    def move(self, start, target, mode):
        distance = deviation(start, target)
        if distance <= PARK_ERROR_DEG:
            return
        self.commanded = True
        self.send(start, velocity=True)
        if mode == 0:
            self.send(start, enable=True)
        deadline = time.monotonic() + 3
        while True:
            q, _, mode = self.read()
            if deviation(start, q) > PARK_ERROR_DEG:
                raise RuntimeError("arm moved during position-mode handoff")
            if mode == 1:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError("position mode was not reached")
        duration = max(1.0, 1.875 * distance / MAX_SPEED_DEG_S, math.sqrt(6 * distance / MAX_ACCEL_DEG_S2))
        begin = time.monotonic()
        settled = None
        while True:
            now = time.monotonic()
            t = min(1.0, (now - begin) / duration)
            fraction = t**3 * (10 + t * (-15 + t * 6))
            goal = tuple(a + (b - a) * fraction for a, b in zip(start, target, strict=True))
            self.send(goal)
            q, dq, mode = self.read()
            if mode != 1 or deviation(goal, q) > 4.0 or max(map(abs, dq)) > 8.0:
                raise RuntimeError("position mode, tracking or velocity limit violated")
            if t == 1.0 and deviation(q, target) <= PARK_ERROR_DEG and max(map(abs, dq)) <= PARK_ERROR_DEG:
                settled = now if settled is None else settled
                if now - settled >= 0.5:
                    return
            else:
                settled = None
            if now - begin > duration + 5.0:
                raise RuntimeError("point 21 did not settle")
            time.sleep(max(0.0, STEP_S - (time.monotonic() - now)))


def dispatch(request, target, observation: Path, station_factory=Station):
    op = request.get("operation")
    if op == "describe":
        return {"ok": True, "stages": {STAGE: ["inspect", "apply"]}}
    if request.get("stage_id") != STAGE or request.get("arm") != "left" or op not in ("inspect", "apply"):
        return {"ok": False, "status": "unbound", "message": "only the left start point is implemented"}
    with station_factory() as station:
        current, mode = station.checked_state(target)
        if op == "inspect":
            token = uuid.uuid4().hex
            with tempfile.NamedTemporaryFile(mode="w", dir=observation.parent, delete=False) as output:
                json.dump({"id": token, "q": current, "time": time.monotonic()}, output)
            Path(output.name).replace(observation)
            delta = deviation(current, target)
            return {"ok": True, "observation_id": token, "ready": True, "done": delta <= PARK_ERROR_DEG,
                    "delta_deg": delta, "joints_deg": current}
        snapshot = json.loads(observation.read_text())
        observation.unlink()
        if (snapshot["id"] != request.get("after") or not 0 <= time.monotonic() - snapshot["time"] <= LEASE_AGE_S
                or deviation(current, joints(snapshot["q"])) > PARK_ERROR_DEG):
            raise RuntimeError("point-21 inspection is stale or joints changed before dispatch")
        station.move(current, target, mode)
        return {"ok": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, _cancel)
    try:
        request = json.loads(args.request)
        target = load_profile(Path.cwd(), HERE / "install_right_profile.json")
        reply = dispatch(request, target, HERE / ".point21-observation.json")
    except Cancelled:
        reply = {"ok": False, "status": "cancelled", "message": "operator stopped"}
    except (OSError, RuntimeError, TypeError, ImportError, ValueError, KeyError) as exc:
        reply = {"ok": False, "status": "point21_refused", "message": str(exc)}
    print("KXD_STAGE " + json.dumps(reply, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
