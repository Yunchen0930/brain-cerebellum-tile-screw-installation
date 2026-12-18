import fcntl
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

import pytest

from kxd_ops import adapters
from kxd_ops.adapters import FakeStation, MarvinRemote
from kxd_ops.cli import main
from kxd_ops.runtime import Runtime
from kxd_ops.staged_tile import build_process, required_operations


def run(station_port, mode="simulate"):
    return Runtime(
        station={"allow_motion": True}, process=build_process(), station_port=station_port, mode=mode,
    ).run("更换第2块瓦片")


def requests(port, stage):
    return [
        item for kind, item in port.calls
        if kind == "tile_stage" and item.get("stage_id") == stage
    ]


def test_source_reviewed_tray_and_install_order():
    ids = [stage["id"] for stage in build_process()["stages"]]
    assert ids[ids.index("left_return_9") + 1] == "release_tray"
    assert ids.index("release_tray") < ids.index("left_return_11") < ids.index("pick_new_tile")
    assert ids.index("prethread_upper") < ids.index("tighten_upper") < ids.index("hold_screw_lower")
    assert ids.index("prethread_lower") < ids.index("tighten_lower")


def test_install_from_21_runs_only_installation_in_source_order():
    process = build_process(install_from_21=True)
    port = FakeStation({})
    result = Runtime(
        station={}, process=process, station_port=port, mode="simulate",
    ).run("从第21点测试安装第2块瓦片")
    assert result["outcome"] == "completed"
    ids = list(result["phases"])
    milestones = [
        "install_point_21", "hold_screw_upper", "install_insert_upper", "seat_screw_upper",
        "prethread_upper", "install_point_22", "install_point_23", "install_point_24",
        "verify_install_right_holes", "tighten_upper", "hold_screw_lower", "install_insert_lower",
        "seat_screw_lower", "prethread_lower", "install_release_lower", "install_lower_return_22",
        "install_lower_return_23", "install_lower_return_24", "tighten_lower", "retreat_tighten_lower",
    ]
    assert ids[0] == milestones[0] and ids[-1] == milestones[-1]
    assert [stage for stage in ids if stage in milestones] == milestones
    assert not {"right_approach_1", "pick_new_tile", "place_new_tile", "home_both"}.intersection(ids)
    assert requests(port, "seat_screw_upper")[-1]["tile_index"] == 2
    assert result["attempts"]["install_point_21"] == 1


def test_install_from_21_preflight_accepts_only_installation_bindings(monkeypatch, capsys):
    import json

    capabilities = required_operations(build_process(install_from_21=True))
    monkeypatch.setattr("kxd_ops.cli.load_yaml", lambda _: {"robot": {"tile_stage_driver": "example"}})
    monkeypatch.setattr(MarvinRemote, "tile_stage", lambda *_: {"ok": True, "stages": capabilities})

    assert main(["tile-check", "--install-from-21"]) == 0
    assert json.loads(capsys.readouterr().out)["unbound_operations"] == {}
    del capabilities["install_point_24"]
    assert main(["tile-check", "--install-from-21"]) == 2
    assert json.loads(capsys.readouterr().out)["unbound_operations"] == {
        "install_point_24": ["inspect", "apply"],
    }

    class Port:
        def tile_stage(self, request):
            assert request["operation"] == "describe"
            return {"ok": True, "stages": capabilities}

    with pytest.raises(PermissionError, match="install_point_24"):
        Runtime(
            station={"allow_motion": True}, process=build_process(install_from_21=True),
            station_port=Port(), mode="execute",
        ).run("安装第1块瓦片")


def test_staged_tile_recovers_the_alignment_only():
    port = FakeStation({})
    result = run(port)
    assert result["outcome"] == "completed"
    correction, = [req for req in requests(port, "seat_screw_upper") if req["operation"] == "correct"]
    assert math.hypot(*correction["offset_mm"].values()) == 2
    assert correction["tile_index"] == 2
    assert [r["operation"] for r in requests(port, "seat_screw_upper")] == ["inspect", "correct", "inspect"]
    assert [r["operation"] for r in requests(port, "prethread_upper")] == ["inspect", "apply", "inspect"]
    assert result["attempts"]["place_new_tile"] == 1


def test_unresolved_screw_does_not_rotate_and_does_not_reset_budget():
    port = FakeStation({})
    port.tile_alignment_misses["seat_screw_upper"] = 10
    result = run(port)
    assert result["outcome"] == "blocked"
    assert result["phases"]["place_new_tile"] == "success"
    assert result["attempts"]["seat_screw_upper"] == 1
    assert len([r for r in requests(port, "seat_screw_upper") if r["operation"] == "correct"]) == 2
    assert requests(port, "prethread_upper") == []


def test_prethread_needs_fresh_seating_evidence_even_after_alignment_passes():
    class Station(FakeStation):
        def tile_stage(self, request):
            reply = super().tile_stage(request)
            if request["stage_id"] == "prethread_upper":
                reply["seated"] = False
            return reply

    port = Station({})
    result = run(port)
    assert result["phases"]["seat_screw_upper"] == "success"
    assert result["phases"]["prethread_upper"] == "blocked"
    assert [r["operation"] for r in requests(port, "prethread_upper")] == ["inspect", "inspect"]


@pytest.mark.parametrize("failure", ["socket", "stale"])
def test_uncertain_prethread_is_never_replayed(failure):
    class Station(FakeStation):
        def tile_stage(self, request):
            reply = super().tile_stage(request)
            if request["stage_id"] == "prethread_upper":
                if request["operation"] == "apply" and failure == "socket":
                    raise OSError("lost SSH after dispatch")
                if request["operation"] == "inspect" and request["after"] and failure == "stale":
                    reply["observation_id"] = request["after"]
            return reply

    port = Station({})
    result = run(port)
    assert result["outcome"] == "blocked"
    assert result["phases"]["prethread_lower"] == "blocked"
    assert len([r for r in requests(port, "prethread_upper") if r["operation"] == "apply"]) == 1
    assert result["reports"][-1].status == ("motion_uncertain" if failure == "socket" else "stage_unverified")


def test_plan_dispatches_no_motion_and_execute_requires_full_binding():
    port = FakeStation({})
    assert run(port, "plan")["outcome"] == "planned"
    assert all(item["operation"] == "inspect" for kind, item in port.calls if kind == "tile_stage")

    class Port:
        def tile_stage(self, request):
            assert request == {"operation": "describe", "tile_index": 2}
            return {"ok": True, "stages": {"right_approach_1": ["inspect", "apply"]}}

    with pytest.raises(PermissionError, match="unbound stage operations"):
        run(Port(), "execute")


def test_broker_refuses_a_second_driver_while_controller_lock_is_held(tmp_path):
    script = Path(__file__).resolve().parents[1] / "remote" / "tile_stage_runner.py"
    driver = tmp_path / "driver.py"
    driver.write_text('print(\'KXD_STAGE {"ok": true}\')\n')
    argv = [sys.executable, str(script), "--driver", str(driver), "--request", '{"operation":"describe"}']
    env = {**os.environ, "HOME": str(tmp_path)}
    with (tmp_path / ".kxd-marvin-stage.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert '"controller_busy"' in subprocess.check_output(argv, text=True, env=env)
    assert '"ok": true' in subprocess.check_output(argv, text=True, env=env)


def test_stopping_operator_lease_terminates_robot_driver_and_releases_lock(tmp_path, monkeypatch):
    with subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stdin.read()"],
        stdin=subprocess.PIPE, start_new_session=True,
    ) as probe:
        try:
            os.killpg(probe.pid, signal.SIGTERM)
        except PermissionError:
            pytest.skip("test environment does not permit signaling child process groups")

    script = Path(__file__).resolve().parents[1] / "remote" / "tile_stage_runner.py"
    driver = tmp_path / "driver.py"
    started, cancelled = tmp_path / "started", tmp_path / "cancelled"
    driver.write_text(
        "import signal, time\n"
        "from pathlib import Path\n"
        "def on_stop(*_):\n"
        f"    Path({str(cancelled)!r}).touch()\n"
        "    raise SystemExit(0)\n"
        "signal.signal(signal.SIGTERM, on_stop)\n"
        f"Path({str(started)!r}).touch()\n"
        "deadline = time.monotonic() + 10\n"
        "while time.monotonic() < deadline: time.sleep(0.05)\n",
    )
    request = '{"operation":"apply","after":"current"}'
    argv = [sys.executable, str(script), "--driver", str(driver), "--request", request]
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("M6S_SSH_PASSWORD", raising=False)
    monkeypatch.setattr(adapters, "ssh_argv", lambda *_: argv)
    assert '"cancelled"' in subprocess.check_output(argv, input="", text=True)
    assert not started.exists()
    port = MarvinRemote({})
    result = {}

    def run_motion():
        result.update(port._run_leased_stage("test broker"))

    worker = threading.Thread(target=run_motion)
    worker.start()
    try:
        deadline = time.monotonic() + 5
        while not started.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert started.exists()
    finally:
        port.stop()
        worker.join(timeout=8)
    assert not worker.is_alive()
    assert cancelled.exists()
    assert '"cancelled"' in result["stdout"]
    with (tmp_path / ".kxd-marvin-stage.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
