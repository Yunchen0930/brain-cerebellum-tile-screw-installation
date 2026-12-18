from kxd_ops.contracts import ExecutionReport, SubtaskCommand
from kxd_ops.runtime import Runtime
from kxd_ops.scene_bench import SceneStation, aspire_scenes, embodied_scene
from kxd_ops.spotter import Spotter, load_lessons
from kxd_ops.vlm import ScriptedVlm


def _run(case: dict, spotter: Spotter):
    station = SceneStation(dict(case["state"]), case["handlers"], case["predicate"], dict(case["fail_once"]))
    if isinstance(station.state.get("basket"), list):
        station.state["basket"] = []
    if isinstance(station.state.get("relations"), list):
        station.state["relations"] = []
    process = {"process_id": case["scene"], "keywords": [case["language"][:8]], "stages": case["stages"]}
    result = Runtime(
        station={"allow_motion": False},
        process=process,
        mode="simulate",
        vlm=ScriptedVlm(),
        station_port=station,
        spotter=spotter,
    ).run(case["language"])
    return result, station


def test_spotter_does_not_call_the_judge_when_every_stage_succeeds():
    case = aspire_scenes()[0]
    spotter = Spotter(lessons=load_lessons(), confirm=1)
    result, station = _run(case, spotter)
    assert result["outcome"] == "completed"
    assert station.satisfied()
    assert spotter.judge_calls == 0
    assert spotter.interventions == 0
    assert spotter.screened_windows == 2


def test_spotter_judges_one_confirmed_miss_and_can_stop_the_suffix():
    case = embodied_scene()
    spotter = Spotter(
        vlm=ScriptedVlm({"recover": [{"action": "block", "reason": "stop this segment"}]}),
        lessons=load_lessons(),
        confirm=1,
    )
    result, station = _run(case, spotter)
    assert spotter.judge_calls == 1
    assert spotter.interventions == 1
    assert result["outcome"] == "blocked"
    assert result["phases"]["see_table"] == "success"
    assert result["phases"]["place_sauce"] == "blocked"
    assert station.satisfied() is False


def test_spotter_retries_one_miss_locally_and_judges_only_the_second_flag():
    once = embodied_scene()
    quiet = Spotter(lessons=load_lessons())
    result, station = _run(once, quiet)
    assert result["outcome"] == "completed"
    assert station.satisfied()
    assert quiet.judge_calls == 0
    assert quiet.flags == 1
    assert result["attempts"]["place_soup"] == 2
    assert result["attempts"]["see_table"] == 1
    assert result["attempts"]["place_sauce"] == 1

    twice = embodied_scene()
    twice["fail_once"] = {"place_soup": 2}
    judge = Spotter(lessons=load_lessons())
    result, station = _run(twice, judge)
    assert judge.judge_calls == 1
    assert judge.flags == 2
    assert result["outcome"] == "blocked"
    assert result["phases"]["see_table"] == "success"
    assert result["phases"]["place_soup"] == "blocked"
    assert result["attempts"].get("place_sauce", 0) == 0
    assert station.satisfied() is False


def test_spotter_does_not_ask_the_judge_to_override_a_safety_stop():
    spotter = Spotter(lessons=load_lessons(), confirm=1)
    command = SubtaskCommand("task", "move", "scene_act", "right", "none", "move")
    report = ExecutionReport(
        task_id="task",
        subtask_id="move",
        skill_id="scene_act",
        phase="blocked",
        success=False,
        status="out_of_bounds",
        error_code="out_of_bounds",
    )
    decision = spotter.consider(command, report)
    assert decision is not None
    assert decision["judge"] is False
    assert decision["action"] == "block"
    assert spotter.judge_calls == 0
