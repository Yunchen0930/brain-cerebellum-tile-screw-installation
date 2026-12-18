import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "remote"))
from install_right_transport import Hardware


def test_taught_move_splits_segments_over_90_deg():
    hw = object.__new__(Hardware)
    hw.limits = {arm: (np.full(7, -180), np.full(7, 180)) for arm in ("left", "right")}
    pose = np.zeros(7)
    hops = []

    def read(_arm):
        return pose.copy()

    def move_once(goals):
        hops.append(float(goals["left"][0]))
        pose[:] = goals["left"]

    hw.read = read
    hw._checked = lambda arm, q: np.asarray(q, dtype=float)
    hw._move_once = move_once
    hw._move({"left": np.array([120.0, 0, 0, 0, 0, 0, 0])})
    assert hops == [60.0, 120.0]
    pose[:] = 0
    with pytest.raises(RuntimeError, match="joint travel envelope"):
        hw._move({"left": np.array([280.0, 0, 0, 0, 0, 0, 0])})


def test_joint_mode_only_addresses_request_arm():
    events = []

    class Sdk:
        def clear_set(self):
            events.append("clear")
            return 1

        def set_vel_acc(self, arm, speed, accel):
            events.append((arm, speed, accel))

        def set_joint_cmd_pose(self, arm, degrees):
            events.append((arm, degrees))

        def set_state(self, arm, mode):
            events.append((arm, mode))

        def send_cmd(self):
            events.append("sent")
            return 1

    hw = object.__new__(Hardware)
    hw.robot = Sdk()
    hw.limits = {arm: (np.full(7, -180), np.full(7, 180)) for arm in ("left", "right")}
    hw._send({"left": [0] * 7}, seed=True, enable=("left",))
    assert events == ["clear", ("A", 12, 12), ("A", [0] * 7), ("A", 1), "sent"]

    class Busy:
        def __init__(self):
            self.clears = 0

        def clear_set(self):
            self.clears += 1
            events.append(("clear", self.clears))
            return self.clears >= 3

        def set_joint_cmd_pose(self, arm, degrees):
            events.append((arm, degrees))

        def send_cmd(self):
            events.append("sent")
            return 1

    events.clear()
    hw.robot = Busy()
    hw._send({"left": [1] * 7})
    assert events == [("clear", 1), ("clear", 2), ("clear", 3), ("A", [1] * 7), "sent"]
    with pytest.raises(RuntimeError, match="J6"):
        hw._send({"right": [0] * 5 + [70, 0]})


def test_rgd_rotation_stops_on_cancel_and_does_not_exceed_two_turns(monkeypatch):
    events = []

    class Gripper:
        def set_opening(self, opening):
            events.append(("hold", opening))

        def rotate_relative(self, rotation):
            events.append(("rotate", rotation))

        def stop(self):
            events.append(("stop",))

    class Aborted(BaseException):
        pass

    def interrupt(*_):
        raise Aborted()

    hw = object.__new__(Hardware)
    monkeypatch.setattr(hw, "grip_status", lambda: {"rotation_deg": 4})
    monkeypatch.setattr(hw, "_gripper", Gripper)
    monkeypatch.setattr(hw, "_settle_grip", interrupt)
    with pytest.raises(Aborted):
        hw.spin_grip_relative(720, 466)
    assert events == [("hold", 466), ("rotate", 720), ("stop",)]
    with pytest.raises(RuntimeError, match="envelope"):
        hw.spin_grip_relative(4210, 466)


def test_spin_feed_turns_to_absolute_target_at_half_speed_then_opens(monkeypatch):
    events = []

    class Gripper:
        rotate_speed = 50

        def set_rotate_speed(self, speed):
            events.append(("speed", speed))
            self.rotate_speed = speed

        def set_absolute_rotation(self, degrees):
            events.append(("abs", degrees))

        def set_opening(self, opening):
            events.append(("open", opening))

        def stop(self):
            events.append(("stop",))

    hw = object.__new__(Hardware)
    monkeypatch.setattr(hw, "_gripper", lambda: Gripper())
    monkeypatch.setattr(hw, "line", lambda *_args, **kwargs: events.append(("line", kwargs["speed_mm_s"])))
    monkeypatch.setattr(hw, "_settle_grip", lambda *_args, **_kwargs: {"rotation_deg": _args[1], "position": _args[0]})
    result = hw.spin_feed_absolute(4800, 466, feed_pose=np.eye(4), speed_mm_s=7 / 1.8, pause_s=0)
    assert events == [
        ("speed", 25), ("abs", 4800), ("open", 466), ("line", 7 / 1.8),
        ("speed", 50), ("abs", 4800), ("open", 1000),
    ]
    assert result["opening"] == 1000 and result["absolute_rotation_deg"] == 4800
    assert ("stop",) not in events


def test_grip_scales_settle_timeout_when_unwinding_from_4800_to_4(monkeypatch):
    seen = {}

    class Gripper:
        def set_absolute_rotation(self, degrees):
            seen["abs"] = degrees

        def set_opening(self, opening):
            seen["open"] = opening

        def stop(self):
            seen["stopped"] = True

    hw = object.__new__(Hardware)
    monkeypatch.setattr(hw, "grip_status", lambda: {"rotation_deg": 4800})
    monkeypatch.setattr(hw, "_gripper", lambda: Gripper())
    monkeypatch.setattr(hw, "_settle_grip", lambda opening, rotation, timeout_s=15, tolerance_deg=8: (
        seen.update(timeout_s=timeout_s, tolerance_deg=tolerance_deg)
        or {"position": opening, "rotation_deg": rotation}
    ))
    result = hw.grip(1000, rotation=4)
    assert result == {"position": 1000, "rotation_deg": 4}
    assert seen["abs"] == 4 and seen["open"] == 1000
    assert seen["timeout_s"] >= 120 and seen["tolerance_deg"] == 50
    assert "stopped" not in seen


def test_full_deploy_packages_every_runtime_file_without_running_a_driver(tmp_path):
    shim = tmp_path / "ssh"
    shim.write_text('#!/usr/bin/env bash\nexec bash -c "${@: -1}"\n')
    shim.chmod(0o700)
    env = {**os.environ, "HOME": str(tmp_path), "PATH": f"{tmp_path}:{os.environ['PATH']}"}
    subprocess.run(["bash", str(ROOT / "scripts/deploy_install_right_point21.sh"), "--full"], check=True, env=env)
    files = {path.name for path in (tmp_path / "kxd_ops/install_right_v1").iterdir()}
    assert files == {"install_right_profile.json", "tile_stage_runner.py", "install_right_driver.py",
                     "install_right_geometry.py", "install_right_point21.py", "install_right_perception.py",
                     "install_right_transport.py", "tile_station_check.py"}
