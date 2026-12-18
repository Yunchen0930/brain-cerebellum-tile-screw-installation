import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

from kxd_ops.runtime import Runtime
from kxd_ops.staged_tile import build_process, required_operations, unbound_operations


ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / "remote" / "install_right_point21.py"
spec = importlib.util.spec_from_file_location("install_right_point21", DRIVER)
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


def test_real_driver_profile_matches_the_audited_source(tmp_path):
    hardware = tmp_path / "scripts" / "hardware"
    hardware.mkdir(parents=True)
    source = hardware / "play_left_arm_right.py"
    source.write_bytes((ROOT / "robot-source" / source.name).read_bytes())
    target = driver.load_profile(tmp_path, ROOT / "robot-source" / "install_right_profile.json")
    assert target == (26.387, -43.797, 24.869, -63.451, -122.257, 51.307, 17.721)
    source.write_text("# different revision")
    with pytest.raises(RuntimeError, match="differs"):
        driver.load_profile(tmp_path, ROOT / "robot-source" / "install_right_profile.json")


def test_one_pose_uses_live_inspection_revalidates_and_never_advertises_full_workflow(tmp_path):
    events = []
    target = (10.0,) * 7

    class Station:
        q = (0.0,) * 7
        station = {}

        def __enter__(self):
            events.append("connect")
            return self

        def __exit__(self, *_):
            events.append("release")

        def checked_state(self, desired):
            assert desired == target
            return self.q, 1

        def move(self, start, desired, mode):
            assert start == self.q and mode == 1
            events.append("move")
            Station.q = desired

        def tile_stage(self, request):
            return driver.dispatch(request, target, tmp_path / ".observation", Station)

    original = {"operation": "describe"}
    caps = Station().tile_stage(original)["stages"]
    assert events == []
    assert caps == required_operations(build_process(point21_only=True))
    # Full install-right starts at point_1 (23 taught approach stages before screw work).
    assert len(unbound_operations(build_process(install_right=True), caps)) == 56
    result = Runtime({"allow_motion": True}, build_process(point21_only=True),
                     station_port=Station(), mode="execute").run("验证第21点")
    assert result["outcome"] == "completed"
    assert events == ["connect", "release", "connect", "move", "release", "connect", "release"]
    request = {"stage_id": driver.STAGE, "arm": "left", "operation": "inspect"}
    token = Station().tile_stage(request)["observation_id"]
    Station.q = (0.0,) * 7
    with pytest.raises(RuntimeError, match="stale"):
        Station().tile_stage({**request, "operation": "apply", "after": token})
    assert events.count("move") == 1


def test_commission_broker_cannot_apply_without_operator_heartbeat(tmp_path):
    request = json.dumps({"stage_id": driver.STAGE, "operation": "apply", "after": "a"})
    command = [sys.executable, str(ROOT / "remote" / "tile_stage_runner.py"),
               "--driver", str(DRIVER), "--request", request]
    reply = subprocess.check_output(command, input="", text=True, env={"HOME": str(tmp_path)})
    assert '"cancelled"' in reply
