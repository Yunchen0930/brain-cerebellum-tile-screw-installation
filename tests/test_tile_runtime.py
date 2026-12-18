from __future__ import annotations

from pathlib import Path

import pytest

from kxd_ops.adapters import FakeStation, nudge_command, program_command, ssh_argv, step_command
from kxd_ops.brain import (
    ExecutionChecker,
    RuleUnderstander,
    Scheduler,
    VlmDecomposer,
    VlmRecovery,
    VlmUnderstander,
    YamlDecomposer,
)
from kxd_ops.cerebellum import (
    CerebellumAgent,
    Executor,
    ToolCall,
    ToolContext,
    ToolSpec,
    build_registry,
    check_bounds,
    end_effector_mismatch,
)
from kxd_ops.config import load_yaml
from kxd_ops.contracts import REPORT_FIELDS, SUBTASK_FIELDS, ExecutionReport, SubtaskCommand, to_skill_result
from kxd_ops.grasp_schedule import unscrew_steps
from kxd_ops.runtime import Runtime
from kxd_ops.skills import tool_step_mm
from kxd_ops.vlm import ScriptedVlm, build_brain_vlm, build_vlm


ROOT = Path(__file__).resolve().parents[1]
STATION = load_yaml(ROOT / "configs" / "station_m6s_lite.yaml")
PROCESS = load_yaml(ROOT / "configs" / "processes" / "tile_replace.yaml")


def _command(**kwargs) -> SubtaskCommand:
    payload = dict(
        task_id="tile_replace_v1",
        subtask_id="seat_upper",
        skill_id="drill_seat",
        arm="right",
        end_effector="rs00_drill",
        goal="seat",
        constraints={"timeout_s": 1},
        completion={"type": "drill_seated", "hole": "upper"},
    )
    payload.update(kwargs)
    return SubtaskCommand(**payload)


def _executor(station, world, vlm, allow_motion=True):
    registry = build_registry()
    context = ToolContext(station=station, world=world, vlm=vlm, limits={
        "max_nudge_mm": 5,
        "max_joint_delta_deg": 20,
        "max_torque_nm": 14,
        "max_rotate_deg": 720,
        "max_speed_deg_s": 20,
        "command_timeout_s": 30,
    })
    return Executor(registry, context, allow_motion=allow_motion), context


def _vlm():
    return ScriptedVlm(
        {
            "drill_seated": [
                {"seated": False, "offset_mm": {"x": 2, "y": 0, "z": 0}, "confidence": 0.4, "reason": "outside"},
                {"seated": True, "offset_mm": {"x": 0, "y": 0, "z": 0}, "confidence": 0.9, "reason": "seated"},
            ]
        }
    )


def test_unified_fields_and_skill_result():
    command = _command()
    assert tuple(command.to_dict()) == SUBTASK_FIELDS
    report = ExecutionReport(
        task_id=command.task_id,
        subtask_id=command.subtask_id,
        skill_id=command.skill_id,
        phase="success",
        success=True,
        status="ok",
    )
    assert tuple(report.to_dict()) == REPORT_FIELDS
    result = to_skill_result(report)
    assert result.success is True
    assert result.skill == "drill_seat"
    assert result.output["subtask_id"] == "seat_upper"


def test_executor_rejects_bounds_mismatch_stale_and_timeout():
    from kxd_ops.adapters import WorldState

    station = FakeStation(STATION)
    world = WorldState(scene_token="scene-1")
    executor, context = _executor(station, world, _vlm())
    command = _command()
    blocked = executor.dispatch(
        ToolCall(
            "apply_nudge",
            "control",
            {"offset_mm": {"x": 40, "y": 0, "z": 0}, "arm": "right", "end_effector": "rs00_drill"},
            command,
            scene_token="scene-1",
        )
    )
    assert blocked.status == "out_of_bounds"
    assert station.nudges == []

    mismatch = executor.dispatch(
        ToolCall(
            "drill_set",
            "control",
            {"torque_nm": 5, "direction": "forward", "enable": True, "arm": "right", "end_effector": "rgd_gripper"},
            command,
            scene_token="scene-1",
        )
    )
    assert mismatch.status == "ee_mismatch"
    assert station.drill_state["enable"] is False

    stale = executor.dispatch(
        ToolCall(
            "apply_nudge",
            "control",
            {"offset_mm": {"x": 1, "y": 0, "z": 0}, "arm": "right", "end_effector": "rs00_drill"},
            command,
            scene_token="scene-0",
        )
    )
    assert stale.status == "stale_scene"

    def slow(call, ctx):
        import time

        time.sleep(0.3)
        return {"ok": True}

    executor.registry.register(
        ToolSpec("slow_move", "control", "test", (), motion=True, timeout_s=0.05, fn=slow)
    )
    rolled = executor.dispatch(ToolCall("slow_move", "control", {}, command, timeout_s=0.05))
    assert rolled.phase == "rolled_back"
    assert rolled.status == "timeout"
    assert world.halted is True
    assert station.rolled_back == "timeout"
    halted = executor.dispatch(
        ToolCall(
            "apply_nudge",
            "control",
            {"offset_mm": {"x": 1, "y": 0, "z": 0}, "arm": "right", "end_effector": "rs00_drill"},
            command,
            scene_token=world.scene_token,
        )
    )
    assert halted.status == "halted"
    assert context.station is station


def test_config_switches_end_effector():
    assert STATION["arms"]["left"]["end_effector"] == "rgd_gripper"
    assert STATION["arms"]["right"]["end_effector"] == "rs00_drill"
    switched = {
        "arms": {
            "left": {"end_effector": "rgd_gripper"},
            "right": {"end_effector": "rgd_gripper"},
        }
    }
    assert end_effector_mismatch(
        {"arm": "right", "end_effector": "rs00_drill"},
        STATION,
    ) == ""
    assert "rgd_gripper" in end_effector_mismatch(
        {"arm": "right", "end_effector": "rs00_drill"},
        switched,
    )
    assert check_bounds({"torque_nm": 15}, {
        "max_nudge_mm": 5,
        "max_torque_nm": 14,
        "max_rotate_deg": 720,
        "max_joint_delta_deg": 20,
        "max_speed_deg_s": 20,
    }, {})


def test_completion_does_not_trust_a_bare_success_flag():
    command = _command()
    report = ExecutionReport(
        task_id=command.task_id,
        subtask_id=command.subtask_id,
        skill_id=command.skill_id,
        phase="success",
        success=True,
        status="ok",
        observations={"seated": False, "hole": "upper"},
    )
    checked = ExecutionChecker(ScriptedVlm()).completion(command, report, None, "simulate")
    assert checked.success is False
    assert checked.status == "completion_failed"


def test_process_rebinds_tile_index_and_keeps_stage_order():
    understanding = RuleUnderstander().run("拆第2块瓦片", PROCESS)
    commands = YamlDecomposer().run(PROCESS, understanding)
    assert understanding["tile_index"] == 2
    assert [item.subtask_id for item in commands][:5] == [
        "perceive_tile",
        "seat_upper",
        "unscrew_upper",
        "seat_lower",
        "unscrew_lower",
    ]
    assert all(item.params["tile_index"] == 2 for item in commands)
    assert commands[2].depends_on == ["seat_upper"]
    assert commands[2].preconditions == ["fact:seated:upper"]


def test_plan_checks_tools_without_sending_motion():
    station_port = FakeStation(STATION)
    result = Runtime(
        station=STATION,
        process=PROCESS,
        mode="plan",
        vlm=_vlm(),
        station_port=station_port,
    ).run("使用天机 M6S 完成一块瓦片的自主拆装")
    assert result["outcome"] == "planned"
    assert station_port.nudges == []
    assert station_port.drill_state["enable"] is False
    assert result["phases"]["home_both"] == "planned"
    assert "drill_set" in result["tools"]["control"]
    assert "vlm_judge" in result["tools"]["perception"]


def test_simulate_seats_with_one_nudge_then_finishes_every_stage():
    station_port = FakeStation(STATION)
    result = Runtime(
        station=STATION,
        process=PROCESS,
        mode="simulate",
        vlm=_vlm(),
        station_port=station_port,
    ).run("使用天机 M6S 完成第2块瓦片的自主拆装")
    assert result["outcome"] == "completed"
    assert result["understanding"]["tile_index"] == 2
    assert len(station_port.nudges) == 1
    assert station_port.nudges[0]["offset_mm"]["x"] == 2
    assert station_port.drill_state["direction"] == "forward"
    seat = next(report for report in result["reports"] if report.subtask_id == "seat_upper")
    assert seat.observations["nudges"] == 1
    assert seat.observations["seated"] is True
    assert result["facts"]["homed"] == "done"
    assert {report.phase for report in result["reports"]} == {"success"}


def test_failed_catch_retries_then_blocks_only_the_suffix():
    station_port = FakeStation(STATION)
    station_port.fail_perception["left:workbench"] = 5
    result = Runtime(
        station=STATION,
        process=PROCESS,
        mode="simulate",
        vlm=_vlm(),
        station_port=station_port,
    ).run("使用天机 M6S 完成一块瓦片的自主拆装")
    assert result["outcome"] == "blocked"
    assert result["phases"]["unscrew_lower"] == "success"
    assert result["phases"]["catch_loose"] == "blocked"
    assert result["phases"]["place_new_tile"] == "blocked"
    assert result["phases"]["home_both"] == "blocked"
    assert result["attempts"]["catch_loose"] == 2
    assert result["attempts"]["unscrew_lower"] == 1
    catch_reports = [report for report in result["reports"] if report.subtask_id == "catch_loose"]
    assert catch_reports[-1].recovery["action"] == "replan_suffix"
    assert "unscrew_lower" in catch_reports[-1].recovery["preserved_subtasks"]
    assert "place_new_tile" in catch_reports[-1].recovery["affected_subtasks"]
    assert sum(1 for name, _ in station_port.calls if name == "drill") == 2


def test_official_program_command_is_whitelisted_and_has_no_secret():
    command = program_command(STATION, "grasp_drill", {})
    assert command is not None
    text = " ".join(command)
    assert "grasp_drill.py" in text
    assert "--allow-large-move" in text
    assert "--execute" in text
    assert "M6S_SSH_PASSWORD" not in text
    assert "123" not in text
    argv = " ".join(ssh_argv(STATION, "true"))
    assert "ubuntu@192.168.31.69" in argv
    assert "BatchMode=yes" in argv
    assert program_command(STATION, "teleop", {}) is None


def test_unscrew_steps_wait_for_the_head_before_the_tray_choice():
    ids = [step["id"] for step in unscrew_steps()]
    assert ids.index("right_approach_3") < ids.index("left_tray_1")
    assert ids.index("left_tray_1") < ids.index("head_tiles") < ids.index("choose_tile")
    assert ids.index("choose_tile") < ids.index("left_tray_5")
    assert ids.index("right_approach_6") < ids.index("wrist_holes") < ids.index("align_upper")
    assert ids.index("align_upper") < ids.index("upper_insert") < ids.index("upper_loosen")
    assert ids.index("align_lower") < ids.index("lower_insert")
    command = step_command(STATION, "right_approach_3", execute=False)
    text = " ".join(command)
    assert "grasp_step.py" in text
    assert "--run right_approach_3" in text
    assert "--execute" not in text
    assert "123" not in text


def test_execute_mode_is_closed_unless_the_station_allows_motion():
    station = dict(STATION)
    station["allow_motion"] = False
    with pytest.raises(PermissionError):
        Runtime(station=station, process=PROCESS, mode="execute", vlm=_vlm()).run("瓦片拆装")


def test_seat_correction_is_one_two_millimetre_tool_step():
    step = tool_step_mm({"x": 6, "y": 8, "z": 0}, 2)
    assert step is not None
    length = (step["x"] ** 2 + step["y"] ** 2 + step["z"] ** 2) ** 0.5
    assert length == pytest.approx(2.0)
    assert tool_step_mm({"x": 0, "y": 0, "z": 0}) is None
    command = nudge_command(STATION, "right", step)
    text = " ".join(command)
    assert "kxd_nudge.py" in text
    assert "--arm B" in text
    assert "--serve" not in text
    assert "123" not in text
    assert "M6S_SSH_PASSWORD" not in text


def test_vllm_client_reads_openai_chat_json():
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from kxd_ops.vlm import OpenAICompatibleVlm

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length))
            assert body["model"] == "Qwen3-VL-4B-Instruct"
            payload = {
                "choices": [
                    {
                        "message": {
                            "content": '{"seated": true, "offset_mm": {"x": 0, "y": 0, "z": 0}, "confidence": 0.8, "reason": "in"}'
                        }
                    }
                ]
            }
            raw = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, fmt, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = OpenAICompatibleVlm(
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
            model="Qwen3-VL-4B-Instruct",
            timeout_s=5,
        )
        client.requires_image = False
        verdict = client.complete("drill_seated", "看孔", [], {})
    finally:
        server.shutdown()
    assert verdict["seated"] is True


def test_execute_splits_brain_text_model_from_qwen3_vl():
    from kxd_ops.cli import _model_clients

    brain = build_brain_vlm(STATION)
    eyes = build_vlm(STATION)
    assert brain.model == "Qwen3.8-Flash-Next"
    assert brain.base_url == "http://192.168.31.123:8000/v1"
    assert brain.max_tokens == 128
    assert brain.enable_thinking is False
    assert brain.api_key == ""
    assert brain.requires_image is False
    assert eyes.model == "Qwen3-VL-4B-Instruct"
    assert eyes.requires_image is True
    planned, planned_brain = _model_clients(STATION, "plan", False)
    assert planned_brain is None
    assert isinstance(planned, ScriptedVlm)
    live, live_brain = _model_clients(STATION, "execute", False)
    assert live.model == "Qwen3-VL-4B-Instruct"
    assert live_brain.model == "Qwen3.8-Flash-Next"


def test_brain_model_binds_the_tile_and_can_stop_a_retry():
    from kxd_ops.adapters import WorldState

    understood = VlmUnderstander(
        ScriptedVlm(
            {
                "understand": [
                    {
                        "process_id": PROCESS["process_id"],
                        "tile_index": 4,
                        "matched_keywords": ["瓦片"],
                        "reuse": True,
                    }
                ]
            }
        )
    ).run("拆第2块瓦片", PROCESS)
    assert understood["tile_index"] == 4
    assert understood["process_id"] == PROCESS["process_id"]
    rejected = VlmUnderstander(
        ScriptedVlm({"understand": [{"process_id": "other", "tile_index": "nope"}]})
    ).run("拆第2块瓦片", PROCESS)
    assert rejected["process_id"] == PROCESS["process_id"]
    assert rejected["tile_index"] == 2
    kept = VlmDecomposer(ScriptedVlm({"decompose": [{"stage_ids": ["not_a_stage"]}]}))
    assert len(kept.run(PROCESS, understood)) == len(PROCESS["stages"])
    failed = _command(subtask_id="catch_loose")
    later = _command(subtask_id="home_both", depends_on=["catch_loose"], skill_id="home")
    scheduler = Scheduler()
    scheduler.load([failed, later])
    world = WorldState()
    world.attempts["catch_loose"] = 1
    report = ExecutionReport(
        task_id=failed.task_id,
        subtask_id=failed.subtask_id,
        skill_id=failed.skill_id,
        phase="failed",
        success=False,
        status="perception_failed",
        error_code="perception_failed",
    )
    recovered = VlmRecovery(ScriptedVlm({"recover": [{"action": "block", "reason": "看不清"}]})).handle(
        failed,
        report,
        [failed, later],
        world,
        scheduler,
    )
    assert recovered.recovery["action"] == "block"
    assert scheduler.phase["catch_loose"] == "blocked"
    assert scheduler.phase["home_both"] == "blocked"


def test_brain_chat_sends_text_without_a_key():
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from kxd_ops.vlm import OpenAICompatibleVlm

    seen = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            seen["body"] = json.loads(self.rfile.read(length))
            seen["auth"] = self.headers.get("Authorization")
            raw = json.dumps({"choices": [{"message": {"content": "你好"}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, fmt, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = OpenAICompatibleVlm(
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
            model="Qwen3.8-Flash-Next",
            api_key="",
            max_tokens=128,
            requires_image=False,
            timeout_s=5,
        )
        reply = client.chat("你好")
    finally:
        server.shutdown()
    assert reply == "你好"
    assert seen["auth"] is None
    assert seen["body"]["model"] == "Qwen3.8-Flash-Next"
    assert seen["body"]["max_tokens"] == 128
    assert seen["body"]["messages"][0]["content"] == "你好"


def test_agents_only_see_their_own_tools():
    from kxd_ops.adapters import WorldState

    executor, context = _executor(FakeStation(STATION), WorldState(scene_token="scene-1"), _vlm(), allow_motion=False)
    perception = CerebellumAgent("perception", executor)
    control = CerebellumAgent("control", executor)
    assert "trigger_vision" in perception.tools()
    assert "drill_set" not in perception.tools()
    assert "apply_nudge" in control.tools()
    assert context.world.scene_token == "scene-1"
    planned = control.call(
        "apply_nudge",
        {"offset_mm": {"x": 1, "y": 0, "z": 0}, "arm": "right", "end_effector": "rs00_drill"},
        _command(),
        scene_token="scene-1",
    )
    assert planned.phase == "planned"
    assert planned.status == "dry_run"
