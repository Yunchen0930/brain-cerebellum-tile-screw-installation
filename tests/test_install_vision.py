import base64
import json
from pathlib import Path
import subprocess
import sys

import pytest

from kxd_ops.adapters import FakeStation
from kxd_ops.cli import main
from kxd_ops.install_vision import judge
from kxd_ops.runtime import Runtime
from kxd_ops.staged_tile import build_process, required_operations


def simulate(port, choose_tile=None):
    return Runtime({}, build_process(install_right=True), mode="simulate", station_port=port,
                   choose_tile=choose_tile).run("安装第2块瓦片")


def ops(port, suffix):
    return [req["operation"] for kind, req in port.calls
            if kind == "tile_stage" and req["stage_id"] == f"right_install_{suffix}"]


def test_install_retries_from_the_correct_checkpoint_only():
    port = FakeStation({})
    result = simulate(port)
    assert result["outcome"] == "completed"
    for screw in (4, 1):
        assert ops(port, f"verify_grasp_{screw}") == ["inspect", "retry_grasp", "inspect"]
        assert ops(port, f"pick_{screw}_lift_40").count("apply") == 1
    for hole in ("upper", "lower"):
        assert ops(port, f"seat_screw_{hole}") == [
            "inspect", "align_pose", "inspect", "reinsert", "inspect",
        ]
        assert ops(port, f"seat_drill_{hole}") == [
            "inspect", "retract", "inspect", "align_pose", "inspect", "reinsert", "inspect",
        ]
        for tool, next_stage in (("screw", "rotate_screw"), ("drill", "tighten")):
            sent, = [req for kind, req in port.calls if kind == "tile_stage"
                     and req["stage_id"] == f"right_install_{next_stage}_{hole}" and req["operation"] == "apply"]
            assert sent["vision_after"].startswith("stage-observation-")
            assert sent["vision_after"] != sent["after"]
    ids = list(result["phases"])
    assert ids.index("right_install_tighten_upper") < ids.index("right_install_pick_1_lift_40")
    assert ids.index("right_install_verify_grasp_4") < ids.index("right_install_face_upper")


def test_operator_uses_latest_left_observation_and_keeps_same_target_for_both_arms():
    class Station(FakeStation):
        scans = []

        def tile_stage(self, request):
            reply = super().tile_stage(request)
            if request["stage_id"] == "right_install_select_tile":
                assert request["tile_index"] is None
                assert request["after"] == (self.scans[-1] if self.scans else "")
                self.scans.append(reply["observation_id"])
                if len(self.scans) == 2:
                    reply["candidates"] = [{"index": 3, "target_id": "left-observed-entity", "label": "新结果"}]
            return reply

    choices = iter([0, 3])
    port = Station({})
    result = simulate(port, lambda candidates, _: next(choices))
    assert result["outcome"] == "completed"
    assert result["understanding"]["selected_tile"] == {
        "index": 3, "target_id": "left-observed-entity", "observation_id": port.scans[-1],
    }
    for stage in ("face_upper", "verify_right_holes", "verify_left_lower_tile", "tighten_lower"):
        calls = [req for kind, req in port.calls if kind == "tile_stage"
                 and req["stage_id"] == f"right_install_{stage}"]
        assert calls and all(req["tile_index"] == 3 and req["target_id"] == "left-observed-entity"
                             and req["selection_observation_id"] == port.scans[-1] for req in calls)


@pytest.mark.parametrize("selection", [None, 99])
def test_no_selection_means_no_approach_even_if_instruction_names_a_tile(selection):
    port = FakeStation({})
    assert simulate(port, lambda *_: selection)["outcome"] == "blocked"
    assert not ops(port, "face_upper")


def test_execute_tile_selection_retries_on_zero_and_transient_scan_failure():
    jpeg = b"\xff\xd8test-jpeg\xff\xd9"
    encoded = base64.b64encode(jpeg).decode("ascii")
    calls = 0
    right_calls = 0

    class Station(FakeStation):
        def tile_stage(self, request):
            nonlocal calls, right_calls
            if request["operation"] == "describe":
                return {"ok": True, "stages": required_operations(build_process(install_right=True))}
            if request["stage_id"] == "right_install_select_tile" and request["operation"] == "inspect":
                calls += 1
                if calls == 2:
                    return {"ok": False, "status": "install_stage_refused",
                            "message": "PerceptionError: left wrist did not return a fresh tile_pair result"}
                reply = super().tile_stage(request)
                reply["annotated_jpeg_b64"] = encoded
                return reply
            if request["stage_id"] == "right_install_verify_right_holes" and request["operation"] == "inspect":
                right_calls += 1
                if right_calls == 1:
                    return {"ok": False, "status": "install_stage_refused",
                            "message": "RuntimeError: cannot associate the selected physical tile unambiguously"}
            reply = super().tile_stage(request)
            if request["operation"] == "inspect" and "jpeg_b64" not in reply and request["stage_id"].startswith(
                ("right_install_verify_grasp_", "right_install_seat_drill_")
            ):
                reply["jpeg_b64"] = encoded
            return reply

    choices = iter([0, 0, 0, 0, 2, 0])
    prompts = []

    class Brain:
        def complete(self, task, prompt, images, ctx):
            prompts.append(prompt)
            return {"verdict": "confirmed", "confidence": 0.99}

    result = Runtime({"allow_motion": True}, build_process(install_right=True), mode="execute",
                     station_port=Station({}), image_brain=Brain(),
                     choose_tile=lambda candidates, _: next(choices)).run("安装瓦片")
    assert result["outcome"] == "completed"
    assert calls == 5
    assert right_calls == 2
    assert all("螺钉尖端是否已经进入指定孔口" not in p for p in prompts)
    assert all("夹住一颗完整螺钉" not in p for p in prompts)


@pytest.mark.parametrize(("stage", "next_stage"), [("verify_right_holes", "approach_drill_upper"),
                                                   ("verify_left_lower_tile", "face_lower")])
def test_other_camera_observation_must_match_selected_physical_tile(stage, next_stage):
    class Station(FakeStation):
        def tile_stage(self, request):
            reply = super().tile_stage(request)
            if request["stage_id"] == f"right_install_{stage}":
                reply["target_matched"] = False
            return reply

    port = Station({})
    assert simulate(port, lambda *_: 2)["outcome"] == "blocked"
    assert not ops(port, next_stage)


def test_install_right_preflight_does_not_accept_preselected_index(capsys, monkeypatch):
    with pytest.raises(SystemExit, match="2"):
        main(["tile-check", "--install-right", "--tile-index", "1"])
    assert "left-camera results" in capsys.readouterr().err
    monkeypatch.setattr("kxd_ops.cli.load_yaml", lambda _: {"robot": {}})
    assert main(["tile-check", "--install-right"]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "install_right_unbound"


@pytest.mark.parametrize(("stage", "block_at", "patch", "motions"), [
    ("verify_grasp_4", "lift_40", {"screw_held": None}, []),
    ("verify_grasp_4", "lift_40", {"at_lift_40": False}, []),
    ("verify_grasp_1", "lift_40", {"screw": 4}, []),
    ("seat_screw_upper", "outside", {"fresh_frame": False}, []),
    ("seat_screw_upper", "outside", {"align_stop": True, "aligned": False, "safe_to_align_pose": False}, []),
    ("seat_screw_lower", "outside", {"lateral_mm": 13.0, "align_stop": True, "aligned": False}, []),
    ("seat_screw_upper", "at_insert", {"inserted": False}, ["align_pose", "reinsert"]),
    ("seat_drill_upper", "aligned", {"geometry": {"tool_axis_inward_base": [0.35, 0, 1]}},
     ["retract", "align_pose"]),
    ("seat_drill_upper", "at_insert", {"geometry": {"retract_delta_base_mm": [0, 0, 4]}}, []),
    ("seat_drill_lower", "at_insert", {"simulation_verdict": "confirmed",
                                       "calibrated_geometry": False}, []),
])
def test_bad_frames_or_geometry_block_before_the_next_motion(stage, block_at, patch, motions):
    class Station(FakeStation):
        def tile_stage(self, request):
            reply = super().tile_stage(request)
            if request["stage_id"] == f"right_install_{stage}" and reply.get("pose_phase") == block_at:
                reply.update({**patch, "geometry": {**reply["geometry"], **patch.get("geometry", {})}})
            return reply

    port = Station({})
    result = simulate(port)
    assert result["outcome"] == "blocked"
    assert [op for op in ops(port, stage) if op != "inspect"] == motions
    assert result["attempts"][f"right_install_{stage}"] == 1
    downstream = {
        "verify_grasp_4": "face_upper", "verify_grasp_1": "face_lower",
        "seat_screw_upper": "rotate_screw_upper", "seat_screw_lower": "rotate_screw_lower",
        "seat_drill_upper": "tighten_upper", "seat_drill_lower": "tighten_lower",
    }
    assert not ops(port, downstream[stage])


@pytest.mark.parametrize("stage", ["verify_grasp_4", "seat_screw_upper", "seat_drill_upper"])
def test_local_attempt_budget_never_restarts_stage(stage):
    port = FakeStation({})
    port.install_vision_misses[stage] = 50
    if stage.startswith("seat_screw"):
        original = port.tile_stage

        def sticky(request, original=original):
            reply = original(request)
            if request["stage_id"].endswith(stage) and request["operation"] == "align_pose":
                port.install_vision_misses[stage] = 50
            return reply

        port.tile_stage = sticky
    result = simulate(port)
    assert result["outcome"] == "blocked"
    if stage.startswith("verify_grasp"):
        assert ops(port, stage).count("retry_grasp") == 2
    elif stage.startswith("seat_screw"):
        assert ops(port, stage).count("align_pose") == 12
        assert "reinsert" not in ops(port, stage)
    else:
        assert ops(port, stage).count("reinsert") == 2
    assert result["attempts"][f"right_install_{stage}"] == 1


def test_pose_adjustment_can_use_more_than_one_fresh_frame_before_reinserting():
    class Station(FakeStation):
        extra_adjustment = True

        def tile_stage(self, request):
            reply = super().tile_stage(request)
            if (request["stage_id"] == "right_install_seat_drill_upper"
                    and reply.get("pose_phase") == "aligned" and self.extra_adjustment):
                reply["alignment_ready"] = False
                self.extra_adjustment = False
            return reply

    port = Station({})
    assert simulate(port)["outcome"] == "completed"
    assert ops(port, "seat_drill_upper") == [
        "inspect", "retract", "inspect", "align_pose", "inspect", "align_pose", "inspect",
        "reinsert", "inspect",
    ]


def test_live_image_judge_never_consumes_simulation_verdict():
    class Brain:
        def complete(self, prompt_id, prompt, paths, schema):
            assert prompt_id == "install_vision"
            assert Path(paths[0]).read_bytes() == jpeg
            return {"verdict": "confirmed", "confidence": 0.9}

    jpeg = b"\xff\xd8test-image-bytes\xff\xd9"
    encoded = base64.b64encode(jpeg).decode("ascii")
    assert judge(Brain(), "execute", "grasp", {"simulation_verdict": "confirmed"}, None) == "unknown"
    assert judge(Brain(), "execute", "grasp", {}, encoded) == "confirmed"


@pytest.mark.parametrize("operation", ["retry_grasp", "retract", "align_pose", "reinsert",
                                       "restart_servo", "return_servo"])
def test_broker_requires_operator_lease_for_visual_recovery(tmp_path, operation):
    broker = Path(__file__).resolve().parents[1] / "remote" / "tile_stage_runner.py"
    driver = tmp_path / "driver.py"
    driver.write_text('raise RuntimeError("must not start")\n')
    request = json.dumps({"operation": operation, "after": "frame"})
    cmd = [sys.executable, str(broker), "--driver", str(driver), "--request", request]
    assert '"cancelled"' in subprocess.check_output(cmd, input="", text=True)


def test_broker_keeps_driver_stderr_when_process_exits(tmp_path):
    broker = Path(__file__).resolve().parents[1] / "remote" / "tile_stage_runner.py"
    driver = tmp_path / "driver.py"
    driver.write_text('import sys\nsys.stderr.write("AttributeError: missing method\\n")\nraise SystemExit(1)\n')
    request = json.dumps({"operation": "inspect"})
    output = subprocess.check_output(
        [sys.executable, str(broker), "--driver", str(driver), "--request", request], text=True)
    assert "missing method" in output


def test_legacy_driver_cannot_claim_install_right_operations():
    old_caps = required_operations(build_process(install_from_21=True))

    class Port:
        def tile_stage(self, request):
            assert request["operation"] == "describe"
            return {"ok": True, "stages": old_caps}

    with pytest.raises(PermissionError, match="right_install_verify_grasp_4"):
        Runtime({"allow_motion": True}, build_process(install_right=True), mode="execute",
                station_port=Port(), image_brain=object()).run("安装第1块瓦片")


def test_align_failure_returns_to_the_servo_pose_and_tries_again():
    class Station(FakeStation):
        def tile_stage(self, request):
            reply = super().tile_stage(request)
            stage = request["stage_id"]
            if (stage == "right_install_seat_screw_upper" and request["operation"] == "inspect"
                    and reply.get("pose_phase") == "outside" and "restart_servo" not in ops(self, "seat_screw_upper")):
                reply.update(align_stop=True, aligned=False, safe_to_align_pose=False,
                             safe_to_reinsert=False, safe_to_restart_servo=True,
                             message="偏差过大：横向 170.77 mm，夹角 30.67°，间隙 307.00 mm")
            return reply

    port = Station({})
    assert simulate(port)["outcome"] == "completed"
    assert ops(port, "seat_screw_upper") == [
        "inspect", "restart_servo", "inspect", "align_pose", "inspect", "reinsert", "inspect",
    ]


def test_repeated_align_failure_returns_home_and_stops():
    class Station(FakeStation):
        restarts = 0

        def tile_stage(self, request):
            reply = super().tile_stage(request)
            if request["operation"] == "restart_servo":
                self.restarts += 1
            if (request["stage_id"] == "right_install_seat_screw_lower" and request["operation"] == "inspect"
                    and reply.get("pose_phase") == "outside"):
                reply.update(align_stop=True, aligned=False, safe_to_align_pose=False,
                             safe_to_reinsert=False, safe_to_return_servo=True,
                             safe_to_restart_servo=self.restarts < 2,
                             message="偏差过大")
            return reply

    port = Station({})
    result = simulate(port)
    assert result["outcome"] == "blocked"
    assert ops(port, "seat_screw_lower") == [
        "inspect", "restart_servo", "inspect", "restart_servo", "inspect", "return_servo",
    ]
    assert "reinsert" not in ops(port, "seat_screw_lower")
    assert not ops(port, "rotate_screw_lower")


def test_profile_is_reproducible_from_the_actual_right_script(tmp_path):
    root = Path(__file__).resolve().parents[1]
    profile = tmp_path / "profile.json"
    subprocess.run([sys.executable, str(root / "scripts" / "audit_tile_sources.py"),
                    "--install-right", "--output", str(profile)], check=True)
    parsed = json.loads(profile.read_text())
    assert profile.read_bytes() == (root / "robot-source" / "install_right_profile.json").read_bytes()
    assert parsed["upper_screw"]["lift_mm"] == parsed["lower_screw"]["lift_mm"] == 40
    assert list(parsed["numbered_points"]) == ["23", "24", "25", "26"]


def test_cli_run_prints_brain_and_cerebellum_trace_to_stderr(tmp_path, capsys):
    code = main(["run", "--install-right", "--mode", "simulate", "--output", str(tmp_path / "sim")])
    assert code == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["outcome"] == "completed"
    for tag in ("[大脑|理解]", "[大脑|分解]", "[大脑|调度]", "[小脑|感知调用]",
                "[小脑|控制调用]", "[大脑|VLM判断]", "[大脑|决策]", "[大脑|验收]"):
        assert tag in captured.err
