"""Station ports. Config selects the arm, the end effector, and this adapter."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import threading
import time
from typing import Any
import uuid


@dataclass
class WorldState:
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    scene_token: str = ""
    facts: dict[str, str] = field(default_factory=dict)
    attempts: dict[str, int] = field(default_factory=dict)
    halted: bool = False
    perception: dict[str, Any] = field(default_factory=dict)
    vision_authorizations: dict[str, str] = field(default_factory=dict)
    selected_tile: dict[str, Any] | None = None


class FakeStation:
    """In-memory station used for the closed-loop rehearsal."""

    def __init__(self, station: dict[str, Any]) -> None:
        self.station = station
        self.calls: list[tuple[str, Any]] = []
        self.nudges: list[dict[str, Any]] = []
        self.fail_perception: dict[str, int] = {}
        self._scene = 0
        self.rolled_back = ""
        self.drill_state = {"enable": False, "torque_nm": 0.0, "direction": "forward"}
        self.gripper_state = {"position": 1000, "rotate_deg": 0.0}
        self.tile_done: set[tuple[int | None, str]] = set()
        self.tile_alignment_misses = {"seat_screw_upper": 1}
        self.install_vision_phase: dict[str, str] = {}
        self.install_vision_misses = {"verify_grasp_4": 1, "verify_grasp_1": 1, "seat_screw_upper": 1,
                                      "seat_screw_lower": 1, "seat_drill_upper": 1, "seat_drill_lower": 1}

    def trigger_vision(self, camera: str, mode: str) -> dict[str, Any]:
        self._scene += 1
        token = f"scene-{self._scene}"
        self.calls.append(("trigger_vision", {"camera": camera, "mode": mode, "scene_token": token}))
        key = f"{camera}:{mode}"
        if self.fail_perception.get(key, 0) > 0:
            self.fail_perception[key] -= 1
            return {
                "ok": False,
                "status": "perception_failed",
                "error": "not_found",
                "mode": mode,
                "camera": camera,
                "scene_token": token,
                "items": [],
                "message": f"{camera} {mode} found nothing",
            }
        return {
            "ok": True,
            "status": "ok",
            "mode": mode,
            "camera": camera,
            "scene_token": token,
            "items": _fake_items(mode),
            "result_image": f"/tmp/kxd_ops_{camera}_{mode}.jpg",
            "message": "simulated perception",
        }

    def read_state(self) -> dict[str, Any]:
        self.calls.append(("read_state", {}))
        return {"ok": True, "status": "ok", "arms": {"left": "idle", "right": "idle"}, "message": "simulated"}

    def apply_nudge(self, arm: str, offset_mm: dict[str, Any]) -> dict[str, Any]:
        self.nudges.append({"arm": arm, "offset_mm": dict(offset_mm)})
        self.calls.append(("apply_nudge", self.nudges[-1]))
        return {"ok": True, "status": "ok", "arm": arm, "offset_mm": offset_mm, "message": "simulated nudge"}

    def gripper(self, position: int, rotate_deg: float) -> dict[str, Any]:
        self.gripper_state = {"position": position, "rotate_deg": rotate_deg}
        self.calls.append(("gripper", dict(self.gripper_state)))
        return {"ok": True, "status": "ok", "gripper_position": position, "rotate_deg": rotate_deg}

    def set_drill(self, torque_nm: float, direction: str, enable: bool) -> dict[str, Any]:
        self.drill_state = {"torque_nm": torque_nm, "direction": direction, "enable": enable}
        self.calls.append(("drill", dict(self.drill_state)))
        return {"ok": True, "status": "ok", "torque_nm": torque_nm, "direction": direction, "enable": enable}

    def home(self, arms: list[str]) -> dict[str, Any]:
        self.calls.append(("home", list(arms)))
        return {"ok": True, "status": "ok", "arms": list(arms), "message": "simulated home"}

    def run_program(self, program: str, args: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(("run_program", {"program": program, "args": args}))
        allowed = set(self.station.get("whitelist_programs") or [])
        if program not in allowed:
            return {"ok": False, "status": "program_missing", "message": program}
        return {"ok": True, "status": "ok", "program": program, "message": "simulated program"}

    def rollback(self, reason: str) -> None:
        self.rolled_back = reason
        self.calls.append(("rollback", reason))

    def tile_stage(self, request: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(("tile_stage", dict(request)))
        stage, op, tile = (request[key] for key in ("stage_id", "operation", "tile_index"))
        hole = request["hole"]
        if stage == "right_install_select_tile" and op == "inspect":
            self._scene += 1
            return {"ok": True, "observation_id": f"stage-observation-{self._scene}", "camera": "left",
                    "fresh_frame": True, "at_rest": True, "candidates": [
                        {"index": 1, "target_id": "sim-tile-a", "label": "左侧瓦片"},
                        {"index": 2, "target_id": "sim-tile-b", "label": "右侧瓦片"},
                    ]}
        if stage.startswith("right_install_") and "screw" in request:
            return self._install_vision_stage(request)
        if op == "apply":
            self.tile_done.add((tile, stage))
            return {"ok": True}
        if op == "correct":
            self.tile_alignment_misses[stage] -= 1
            return {"ok": True}
        self._scene += 1
        aligning = stage.startswith("seat_screw_")
        seated = self.tile_alignment_misses.get(f"seat_screw_{hole}", 0) <= 0
        checking = stage.removeprefix("right_install_").startswith(("verify_", "align_", "locate_screw_")) or stage in {
            "head_tiles", "choose_tile", "wrist_holes", "locate_upper",
        }
        done = (tile, stage) in self.tile_done or checking or (aligning and seated)
        return {
            "ok": True, "observation_id": f"stage-observation-{self._scene}", "done": done,
            "ready": True, "seated": seated, "hole": hole,
            "target_id": request.get("target_id"),
            "target_matched": bool(request.get("target_id")),
            "fresh_frame": True, "camera": request["arm"],
            "safe_to_correct": aligning and not seated,
            "offset_tool_mm": {"x": 1.0, "y": 0.0, "z": 0.0},
            "verified_turns": 2 if stage.startswith("prethread_") and done else 0,
        }

    def _install_vision_stage(self, request: dict[str, Any]) -> dict[str, Any]:
        stage = request["stage_id"].removeprefix("right_install_")
        op = request["operation"]
        if stage.startswith("seat_screw_"):
            if op != "inspect":
                self.install_vision_phase[stage] = {
                    "align_pose": "outside", "reinsert": "at_insert", "retract": "outside",
                    "restart_servo": "outside", "return_servo": "outside",
                }[op]
                if op == "align_pose":
                    self.install_vision_misses[stage] = 0
                return {"ok": True}
            self._scene += 1
            phase = self.install_vision_phase.get(stage, "outside")
            missed = phase == "outside" and self.install_vision_misses.get(stage, 0) > 0
            aligned = phase == "outside" and not missed
            return {
                "ok": True, "observation_id": f"stage-observation-{self._scene}", "frame_number": self._scene,
                "pose_phase": "at_insert" if phase == "at_insert" else "outside",
                "fresh_frame": True, "at_rest": True, "target_locked": True,
                "camera": "left", "hole": request["hole"], "tile_index": request["tile_index"],
                "target_id": request.get("target_id"),
                "screw": request["screw"], "inserted": phase == "at_insert",
                "aligned": aligned, "align_stop": False,
                "align_phase": "axis", "align_retry": False, "phase_advanced": False,
                "safe_to_align_pose": missed, "safe_to_reinsert": aligned, "safe_to_retract": True,
                "lateral_mm": 4.37 if missed else 0.1, "angle_deg": 2.86 if missed else 0.1,
                "gap_mm": 9.0 if missed else 1.0, "adjustment_mm": 4.0 if missed else 0.0,
                "adjustment_deg": 2.86 if missed else 0.0,
                "simulation_verdict": "confirmed", "message": "", "geometry": {},
            }
        grasp = stage.startswith("verify_grasp_")
        initial = "lift_40" if grasp else "at_insert"
        if op != "inspect":
            phases = {"retry_grasp": initial, "retract": "withdrawn", "align_pose": "aligned", "reinsert": initial}
            self.install_vision_phase[stage] = phases[op]
            if op in {"retry_grasp", "reinsert"}:
                self.install_vision_misses[stage] = self.install_vision_misses.get(stage, 0) - 1
            return {"ok": True}
        self._scene += 1
        phase = self.install_vision_phase.get(stage, initial)
        missed = phase == initial and self.install_vision_misses.get(stage, 0) > 0
        reply = {
            "ok": True, "observation_id": f"stage-observation-{self._scene}", "frame_number": self._scene,
            "pose_phase": phase, "fresh_frame": True, "at_rest": True, "target_locked": True,
            "camera": request["arm"], "hole": request["hole"], "tile_index": request["tile_index"],
            "target_id": request.get("target_id"),
            "at_lift_40": grasp, "screw": request["screw"],
            "simulation_verdict": "rejected" if missed else "confirmed",
            "axially_clear": phase in {"withdrawn", "aligned"},
            "alignment_ready": phase == "aligned",
            "calibrated_geometry": True, "retract_holds_orientation": True,
            "geometry": {
                "target_axis_inward_base": [0, 0, 1], "tool_axis_inward_base": [0.008, 0, 1],
                "target_point_base_mm": [0, 0, 0], "tip_point_base_mm": [0.2, 0, 0],
                "feed_axis_inward_base": [0, 0, 1], "retract_delta_base_mm": [0, 0, -4],
            },
            "within_nominal_envelope": True, "adjustment_mm": 1.0, "adjustment_deg": 0.5,
            **{f"safe_to_{operation}": True for operation in ("retry_grasp", "retract", "align_pose", "reinsert")},
        }
        if grasp:
            reply.update(screw_held=not missed, grasp_score=0.2 if missed else 0.95, grasp_error="")
        return reply

    def stop(self) -> dict[str, Any]:
        self.calls.append(("stop", {}))
        return {"ok": True, "status": "ok", "message": "simulated stop"}

    def seat_image(self, hole: str) -> str:
        images = (self.station.get("perception") or {}).get("seat_images") or {}
        return str(images.get(hole) or f"/tmp/grasp_drill_seat_{hole}.jpg")


class MarvinRemote:
    """SSH port to the k01 computer. A nudge is one SDK straight-line move.

    The password is taken from ``M6S_SSH_PASSWORD`` at call time and is not written
    into commands, logs, or this object.
    """

    def __init__(self, station: dict[str, Any]) -> None:
        self.station = station
        self.rolled_back = ""
        self._process: subprocess.Popen[str] | None = None
        self._stage_cancelled = threading.Event()
        self._stage_idle = threading.Event()
        self._stage_idle.set()

    def trigger_vision(self, camera: str, mode: str) -> dict[str, Any]:
        command = vision_command(self.station, camera, mode)
        result = self._run(command, timeout=20)
        return {
            "ok": result["returncode"] == 0,
            "status": "ok" if result["returncode"] == 0 else "perception_failed",
            "mode": mode,
            "camera": camera,
            "scene_token": f"remote-{camera}-{mode}",
            "message": result["stdout"][-500:] or result["stderr"][-500:],
            "result_image": "",
        }

    def read_state(self) -> dict[str, Any]:
        result = self._run(session_command(self.station, "status"), timeout=20)
        text = result["stdout"] + result["stderr"]
        ok = result["returncode"] == 0 and "ARM_OK" in result["stdout"]
        return {"ok": ok, "status": "ok" if ok else "tool_failed", "message": text[-800:]}

    def apply_nudge(self, arm: str, offset_mm: dict[str, Any]) -> dict[str, Any]:
        command = nudge_command(self.station, arm, offset_mm)
        result = self._run(command, timeout=25)
        text = result["stdout"] + result["stderr"]
        ok = result["returncode"] == 0 and "NUDGE_OK" in result["stdout"]
        return {
            "ok": ok,
            "status": "ok" if ok else "tool_failed",
            "arm": arm,
            "offset_mm": offset_mm,
            "message": text[-800:],
        }

    def gripper(self, position: int, rotate_deg: float) -> dict[str, Any]:
        del position, rotate_deg
        return {
            "ok": False,
            "status": "program_missing",
            "message": "RGD has no reviewed one-shot close/rotate command yet",
        }

    def set_drill(self, torque_nm: float, direction: str, enable: bool) -> dict[str, Any]:
        del torque_nm, direction, enable
        return {
            "ok": False,
            "status": "program_missing",
            "message": "RS00 one-shot torque is not exposed; use the whitelisted grasp_drill program",
        }

    def home(self, arms: list[str]) -> dict[str, Any]:
        del arms
        return {"ok": False, "status": "program_missing", "message": "home primitive is not installed on k01"}

    def run_program(self, program: str, args: dict[str, Any]) -> dict[str, Any]:
        command = program_command(self.station, program, args)
        if command is None:
            return {"ok": False, "status": "program_missing", "message": program}
        result = self._run(command, timeout=float((self.station.get("safety") or {}).get("command_timeout_s", 30)))
        ok = result["returncode"] == 0
        return {
            "ok": ok,
            "status": "ok" if ok else "tool_failed",
            "program": program,
            "message": (result["stdout"] + result["stderr"])[-800:],
        }

    def tile_stage(self, request: dict[str, Any]) -> dict[str, Any]:
        robot = self.station["robot"]
        broker, driver = robot.get("tile_stage_broker"), robot.get("tile_stage_driver")
        if not broker or not driver:
            return {"ok": False, "status": "program_missing", "message": "tile stage broker/driver not configured"}
        request = {**request, "request_id": uuid.uuid4().hex}
        args = ["python", broker, "--driver", driver, "--request", json.dumps(request, ensure_ascii=False)]
        ros = "source /opt/ros/humble/setup.bash && " if robot.get("tile_stage_ros") else ""
        remote = (
            ros + f"cd {shlex.quote(robot['teleop_repo'])} && source scripts/marvin_env.sh && "
            + shlex.join(args)
        )
        if request["operation"] in {"inspect", "describe"}:
            result = self._run(["bash", "-lc", remote], timeout=58)
        else:
            stage_id = str(request.get("stage_id") or "")
            # Taught approach points may command large absolute RGD swings
            # (e.g. point 12→13: 902° → -1°); keep the operator lease open.
            unwinds_grip = stage_id.endswith((
                "lower_return_before_22", "lower_return_22",
            )) or any(stage_id.endswith(f"point_{n}") for n in range(1, 27))
            lease_s = 190 if request["operation"] == "reinsert" else 160 if unwinds_grip else 65
            result = self._run_leased_stage(remote, lease_s=lease_s)
        for line in reversed(result["stdout"].splitlines()):
            if not line.startswith("KXD_STAGE "):
                continue
            try:
                reply = json.loads(line.removeprefix("KXD_STAGE "))
            except ValueError:
                continue
            if isinstance(reply, dict) and reply.get("request_id") == request["request_id"]:
                if result["returncode"] == 0 or reply.get("ok") is False:
                    return reply
                break
        detail = "\n".join(result.get(name, "") for name in ("stderr", "stdout")).strip().splitlines()
        tail = detail[-1][:300] if detail else f"exit {result['returncode']}"
        return {"ok": False, "status": "stage_transport", "message": "no matching stage reply from robot: " + tail}

    def rollback(self, reason: str) -> None:
        self.rolled_back = reason
        self._stage_cancelled.set()
        process = self._process
        if process is not None and process.poll() is None:
            process.terminate()

    def stop(self) -> dict[str, Any]:
        self.rollback("stop")
        self._stage_idle.wait(timeout=7)
        return {"ok": True, "status": "stop_requested", "message": "stage heartbeat stopped; not a hardware e-stop"}

    def _run_leased_stage(self, remote: str, lease_s: float = 65) -> dict[str, Any]:
        """Keep the one remote motion alive until stop, timeout or SSH loss."""
        self._stage_idle.clear()
        askpass = None
        try:
            if self._stage_cancelled.is_set():
                return {"returncode": 130, "stdout": "", "stderr": "cancelled before dispatch"}
            env, askpass = ssh_env()
            ssh = ssh_argv(self.station, remote)
            deadline = time.monotonic() + lease_s
            with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as stdout, \
                 tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as stderr, \
                 subprocess.Popen(
                     ssh, stdin=subprocess.PIPE, stdout=stdout, stderr=stderr, env=env,
                     text=True, start_new_session=True,
                 ) as process:
                try:
                    while process.poll() is None and not self._stage_cancelled.is_set() and time.monotonic() < deadline:
                        try:
                            process.stdin.write(".")
                            process.stdin.flush()
                        except BrokenPipeError:
                            break
                        self._stage_cancelled.wait(timeout=0.4)
                finally:
                    try:
                        process.stdin.close()  # EOF asks the robot broker to cancel immediately.
                    except BrokenPipeError:
                        pass
                    try:
                        process.wait(timeout=6)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                stdout.seek(0)
                stderr.seek(0)
                return {"returncode": process.returncode, "stdout": stdout.read(), "stderr": stderr.read()}
        finally:
            if askpass is not None:
                askpass.unlink(missing_ok=True)
            self._stage_idle.set()

    def seat_image(self, hole: str) -> str:
        images = (self.station.get("perception") or {}).get("seat_images") or {}
        return str(images.get(hole) or "")

    def _run(self, command: list[str], timeout: float) -> dict[str, Any]:
        remote = command[-1] if command[:2] == ["bash", "-lc"] else " ".join(shlex.quote(part) for part in command)
        ssh = ssh_argv(self.station, remote)
        env, askpass = ssh_env()
        self._process = subprocess.Popen(
            ssh,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        try:
            stdout, stderr = self._process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.rollback("timeout")
            stdout, stderr = self._process.communicate(timeout=5)
            return {"returncode": 124, "stdout": stdout, "stderr": stderr}
        finally:
            if askpass is not None:
                askpass.unlink(missing_ok=True)
        return {"returncode": self._process.returncode, "stdout": stdout, "stderr": stderr}


def vision_command(station: dict[str, Any], camera: str, mode: str) -> list[str]:
    topics = (station.get("perception") or {}).get("topics") or {}
    topic = topics.get(camera)
    if not topic:
        raise KeyError(f"no perception topic for {camera}")
    remote = (
        "export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0}; "
        "source /opt/ros/humble/setup.bash; "
        f"ros2 topic pub --once {shlex.quote(topic)} std_msgs/msg/String "
        + shlex.quote("{data: '" + mode + "'}")
    )
    return ["bash", "-lc", remote]


def _arm_python(station: dict[str, Any], arguments: str) -> list[str]:
    robot = station["robot"]
    script = robot.get("nudge_script") or "/home/ubuntu/kxd_ops/kxd_nudge.py"
    remote = (
        f"cd {shlex.quote(robot['teleop_repo'])} && source scripts/marvin_env.sh && "
        f"python {shlex.quote(script)} {arguments}"
    )
    return ["bash", "-lc", remote]


def session_command(station: dict[str, Any], action: str, arm: str = "B") -> list[str]:
    if action != "status":
        raise ValueError(action)
    return _arm_python(station, f"--status --arm {shlex.quote(arm)}")


def step_command(station: dict[str, Any], step_id: str, execute: bool = False) -> list[str]:
    robot = station["robot"]
    script = robot.get("step_script") or "/home/ubuntu/kxd_ops/grasp_step.py"
    flags = " --execute --allow-large-move" if execute else ""
    remote = (
        f"cd {shlex.quote(robot['teleop_repo'])} && source scripts/marvin_env.sh && "
        f"python {shlex.quote(script)} --run {shlex.quote(step_id)}{flags}"
    )
    return ["bash", "-lc", remote]


def nudge_command(station: dict[str, Any], arm: str, offset_mm: dict[str, Any]) -> list[str]:
    arm_id = {"left": "A", "right": "B"}.get(arm, arm)
    arguments = (
        f"--arm {shlex.quote(str(arm_id))} "
        f"--dx {float(offset_mm.get('x', 0.0)):.4f} "
        f"--dy {float(offset_mm.get('y', 0.0)):.4f} "
        f"--dz {float(offset_mm.get('z', 0.0)):.4f}"
    )
    return _arm_python(station, arguments)


def program_command(station: dict[str, Any], program: str, args: dict[str, Any]) -> list[str] | None:
    del args
    allowed = set(station.get("whitelist_programs") or [])
    if program not in allowed:
        return None
    robot = station["robot"]
    if program == "read_feedback":
        return session_command(station, "status")
    if program == "grasp_drill":
        # This program is the screw plan and the UDP owner while it runs.
        # The arm session must be stopped first; a second connect() is rejected.
        remote = (
            f"cd {shlex.quote(robot['teleop_repo'])} && source scripts/marvin_env.sh && "
            "python scripts/hardware/grasp_drill.py --allow-large-move --execute "
            f"--robot-ip {shlex.quote(str(robot['controller_ip']))}"
        )
        return ["bash", "-lc", remote]
    if program == "vision_trigger":
        return vision_command(station, "head", "holes")
    return None


def ssh_argv(station: dict[str, Any], remote_command: str) -> list[str]:
    robot = station["robot"]
    target = f"{robot['user']}@{robot['host']}"
    options = ["-T", "-o", "ConnectTimeout=5", "-o", "NumberOfPasswordPrompts=1"]
    if os.environ.get("M6S_SSH_PASSWORD"):
        options.extend(["-o", "PreferredAuthentications=password,publickey"])
    else:
        options.extend(["-o", "BatchMode=yes"])
    return ["ssh", *options, target, remote_command]


def ssh_env() -> tuple[dict[str, str], Path | None]:
    """Answer SSH from the environment. The secret is not written into the askpass file."""
    env = os.environ.copy()
    if not env.get("M6S_SSH_PASSWORD"):
        return env, None
    fd, filename = tempfile.mkstemp(prefix="kxd-askpass-")
    path = Path(filename)
    with os.fdopen(fd, "w", encoding="utf-8") as script:
        script.write("#!/bin/sh\nprintf '%s\\n' \"$M6S_SSH_PASSWORD\"\n")
    path.chmod(0o700)
    env["SSH_ASKPASS"] = str(path)
    env["SSH_ASKPASS_REQUIRE"] = "force"
    env["DISPLAY"] = env.get("DISPLAY") or "dummy"
    return env, path


def _fake_items(mode: str) -> list[dict[str, Any]]:
    if mode == "holes":
        return [
            {"id": "T1_upper", "tile": 1, "name": "upper", "ok": True},
            {"id": "T1_lower", "tile": 1, "name": "lower", "ok": True},
        ]
    if mode == "screws":
        return [{"id": "S1", "name": "screw", "ok": True}, {"id": "S2", "name": "screw", "ok": True}]
    if mode == "tiles":
        return [{"id": "new_tile", "name": "tile", "ok": True}]
    if mode == "workbench":
        return [
            {"id": "old_tile", "name": "tile", "ok": True},
            {"id": "loose_screw", "name": "screw", "ok": True},
        ]
    return []
