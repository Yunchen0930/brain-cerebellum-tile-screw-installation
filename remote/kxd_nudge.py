#!/usr/bin/env python3
"""One Marvin UDP owner for the whole task.

The controller accepts a single SDK connection. ``grasp_drill.py``,
MarvinPlatform, and ``robot_node`` are other owners, so they must be stopped
before ``--serve``. After that, every 2 mm correction is a local socket
request. The client does not call ``connect()``.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import sys
import time
from pathlib import Path


STEP_LIMIT_MM = 2.0
MAX_JOINT_DELTA_DEG = 20.0
MAX_JOINT_SPEED_DEG_S = 20.0
PLAN_VEL_MM_S = 10.0
PLAN_ACC_MM_S2 = 20.0
PLAN_HZ = 50
VEL_RATIO = 10
SOCKET_PATH = "/tmp/kxd_arm_session.sock"


def tool_offset_ok(dx: float, dy: float, dz: float) -> str:
    values = (dx, dy, dz)
    if any(abs(value) > STEP_LIMIT_MM + 0.05 for value in values):
        return "tool offset exceeds 2 mm"
    length = (dx * dx + dy * dy + dz * dz) ** 0.5
    if length > STEP_LIMIT_MM + 0.05:
        return "tool offset length exceeds 2 mm"
    if length < 1e-4:
        return "tool offset is empty"
    return ""


def apply_tool_translation(pose, dx: float, dy: float, dz: float):
    moved = [list(row) for row in pose]
    for row in range(3):
        moved[row][3] = pose[row][3] + pose[row][0] * dx + pose[row][1] * dy + pose[row][2] * dz
    return moved


def trajectory_within_limits(start, points, frequency: int) -> str:
    if not points:
        return "planner returned no points"
    previous = list(start)
    step_s = 1.0 / frequency
    for point in points:
        if any(abs(float(a) - float(b)) > MAX_JOINT_DELTA_DEG for a, b in zip(point, start)):
            return "planned joint delta exceeds 20 deg"
        if any(abs(float(a) - float(b)) / step_s > MAX_JOINT_SPEED_DEG_S for a, b in zip(point, previous)):
            return "planned joint speed exceeds 20 deg/s"
        previous = list(point)
    return ""


def _byte(value) -> bytes:
    if isinstance(value, (bytes, bytearray)):
        return bytes(value[:1] or b"\x00")
    if isinstance(value, int):
        return bytes([value & 0xFF])
    return b"\x00"


def arm_index(arm: str) -> tuple[str, int]:
    name = {"left": "A", "right": "B"}.get(arm, arm)
    if name not in {"A", "B"}:
        raise ValueError(f"unknown arm {arm}")
    return name, 0 if name == "A" else 1


class ArmSession:
    """Holds the only Marvin connection and applies tool-frame steps on request."""

    def __init__(self, sdk_root: str, config: str) -> None:
        self.sdk = Path(sdk_root)
        self.config = config
        self.robot = None
        self.dcss = None
        self.kine = {}

    def open(self, robot_ip: str) -> None:
        sys.path.insert(0, str(self.sdk))
        from SDK_PYTHON.fx_kine import Marvin_Kine
        from SDK_PYTHON.fx_robot import DCSS, Marvin_Robot

        self.robot = Marvin_Robot()
        if not self.robot.connect(robot_ip):
            raise RuntimeError(
                "connect failed; stop grasp_drill.py, MarvinPlatform, and robot_node so this session can own the UDP port"
            )
        if hasattr(self.robot, "local_log_switch"):
            self.robot.local_log_switch("0")
        self.dcss = DCSS()
        last = None
        fresh = False
        for _ in range(30):
            data = self.robot.subscribe(self.dcss)
            serial = data["outputs"][0]["frame_serial"]
            fresh = fresh or (serial not in (0, last))
            last = serial
            time.sleep(0.01)
        if not fresh:
            raise RuntimeError("feedback is not updating")
        self.robot.check_error_and_clear(self.dcss)
        for index in (0, 1):
            kine = Marvin_Kine()
            path = self.config if Path(self.config).is_absolute() else str(self.sdk / self.config)
            loaded = kine.load_config(arm_type=index, config_path=path)
            kine.initial_kine(
                robot_type=loaded["TYPE"][index],
                dh=loaded["DH"][index],
                pnva=loaded["PNVA"][index],
                j67=loaded["BD"][index],
            )
            self.kine[index] = kine

    def close(self) -> None:
        robot = self.robot
        self.robot = None
        if robot is not None:
            robot.release_robot()

    def status(self, arm: str) -> dict:
        name, index = arm_index(arm)
        data = self.robot.subscribe(self.dcss)
        state = data["states"][index]
        output = data["outputs"][index]
        return {
            "ok": True,
            "arm": name,
            "cur_state": state["cur_state"],
            "err_code": state["err_code"],
            "joints_deg": [float(value) for value in output["fb_joint_pos"]],
        }

    def nudge(self, arm: str, dx: float, dy: float, dz: float) -> dict:
        reason = tool_offset_ok(dx, dy, dz)
        if reason:
            return {"ok": False, "message": reason}
        name, index = arm_index(arm)
        data = self.robot.subscribe(self.dcss)
        state = data["states"][index]
        output = data["outputs"][index]
        if state["cur_state"] not in (0, 1) or state["err_code"] != 0:
            return {"ok": False, "message": f"arm {name} state {state['cur_state']} error {state['err_code']}"}
        if any(abs(float(value)) > 0.5 for value in output["fb_joint_vel"]):
            return {"ok": False, "message": "arm is still moving"}
        joints = [float(value) for value in output["fb_joint_pos"]]
        kine = self.kine[index]
        start_pose = kine.fk(joints)
        end_pose = apply_tool_translation(start_pose, dx, dy, dz)
        points, point_set = kine.movLA(
            kine.mat4x4_to_xyzabc(start_pose),
            kine.mat4x4_to_xyzabc(end_pose),
            joints,
            vel=PLAN_VEL_MM_S,
            acc=PLAN_ACC_MM_S2,
            freq_hz=PLAN_HZ,
        )
        if point_set is None:
            return {"ok": False, "message": "cartesian plan failed"}
        try:
            limit = trajectory_within_limits(joints, points, PLAN_HZ)
            if limit:
                return {"ok": False, "message": limit}
            robot = self.robot
            robot.clear_set()
            robot.set_vel_acc(name, VEL_RATIO, VEL_RATIO)
            robot.set_joint_cmd_pose(name, joints)
            robot.send_cmd()
            if state["cur_state"] == 0:
                time.sleep(0.2)
                robot.clear_set()
                robot.set_state(name, 1)
                robot.send_cmd()
                time.sleep(1.0)
            deadline = time.monotonic() + 3.0
            while robot.subscribe(self.dcss)["states"][index]["cur_state"] != 1:
                if time.monotonic() > deadline:
                    return {"ok": False, "message": "position mode was not reached"}
                time.sleep(0.05)
            robot.setPln_Cart(name, point_set)
            saw_motion = False
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                latest = robot.subscribe(self.dcss)["outputs"][index]
                running = _byte(latest.get("traj_state")) != b"\x00"
                saw_motion = saw_motion or running
                stopped = _byte(latest.get("low_speed_flag")) == b"\x01" or all(
                    abs(float(value)) < 0.5 for value in latest["fb_joint_vel"]
                )
                if saw_motion and not running and stopped:
                    return {
                        "ok": True,
                        "arm": name,
                        "offset_mm": {"x": dx, "y": dy, "z": dz},
                        "frame": "tool",
                    }
                time.sleep(0.05)
            return {"ok": False, "message": "trajectory did not finish"}
        finally:
            try:
                kine.destroy_point_set(point_set)
            except Exception:
                pass


def serve(robot_ip: str, sdk_root: str, config: str) -> int:
    session = ArmSession(sdk_root, config)
    try:
        session.open(robot_ip)
    except Exception as exc:
        print(f"ARM_SESSION_REFUSED {exc}")
        session.close()
        return 2
    path = Path(SOCKET_PATH)
    if path.exists():
        path.unlink()
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(SOCKET_PATH)
    os.chmod(SOCKET_PATH, 0o600)
    server.listen(4)
    print(f"ARM_SESSION_READY {SOCKET_PATH}", flush=True)

    def _stop(signum, _frame) -> None:
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    try:
        while True:
            connection, _ = server.accept()
            with connection:
                raw = b""
                while b"\n" not in raw:
                    chunk = connection.recv(65536)
                    if not chunk:
                        break
                    raw += chunk
                if not raw:
                    continue
                try:
                    request = json.loads(raw.decode())
                    if request.get("cmd") == "status":
                        reply = session.status(str(request.get("arm") or "B"))
                    elif request.get("cmd") == "nudge":
                        reply = session.nudge(
                            str(request["arm"]),
                            float(request["dx"]),
                            float(request["dy"]),
                            float(request["dz"]),
                        )
                    elif request.get("cmd") == "release":
                        reply = {"ok": True, "message": "releasing"}
                        connection.sendall((json.dumps(reply) + "\n").encode())
                        return 0
                    else:
                        reply = {"ok": False, "message": "unknown command"}
                except Exception as exc:
                    reply = {"ok": False, "message": str(exc)}
                connection.sendall((json.dumps(reply) + "\n").encode())
    finally:
        server.close()
        path.unlink(missing_ok=True)
        session.close()


def client(payload: dict) -> int:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.settimeout(30)
        sock.connect(SOCKET_PATH)
    except OSError:
        print("NUDGE_REFUSED arm session is not running; stop grasp_drill.py and start kxd_nudge.py --serve")
        return 2
    sock.sendall((json.dumps(payload) + "\n").encode())
    raw = b""
    while b"\n" not in raw:
        chunk = sock.recv(65536)
        if not chunk:
            break
        raw += chunk
    reply = json.loads(raw.decode() or "{}")
    print(json.dumps(reply, ensure_ascii=False))
    if reply.get("ok"):
        print("NUDGE_OK" if payload.get("cmd") == "nudge" else "ARM_OK")
        return 0
    print(f"NUDGE_REFUSED {reply.get('message') or 'session refused'}")
    return 2


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--arm", default="B", choices=("A", "B", "left", "right"))
    parser.add_argument("--dx", type=float, default=0.0)
    parser.add_argument("--dy", type=float, default=0.0)
    parser.add_argument("--dz", type=float, default=0.0)
    parser.add_argument("--robot-ip", default="192.168.1.190")
    parser.add_argument("--sdk-root", default="/home/ubuntu/marvin/TJ/TJ_FX_ROBOT_CONTRL_SDK-master")
    parser.add_argument("--config", default="CommonConfig/M6S-Lite-CCS-615-AB-NN.MvKDCfg")
    args = parser.parse_args()
    if args.serve:
        return serve(args.robot_ip, args.sdk_root, args.config)
    if args.status:
        return client({"cmd": "status", "arm": args.arm})
    return client({"cmd": "nudge", "arm": args.arm, "dx": args.dx, "dy": args.dy, "dz": args.dz})


if __name__ == "__main__":
    raise SystemExit(main())
