"""Operator entrypoint. The default mode plans the tile process and does not move the robot."""

from __future__ import annotations

import argparse
import base64
from datetime import datetime
import json
from pathlib import Path
import sys

from . import __version__
from .adapters import MarvinRemote, step_command
from .config import load_yaml
from .grasp_schedule import unscrew_steps
from .install_vision import MAX_JPEG_BYTES, PROMPTS as INSTALL_VISION_PROMPTS, judge as judge_install_image
from .scene_bench import run_catalog
from .contracts import REPORT_FIELDS, SUBTASK_FIELDS
from .brain import VlmDecomposer, VlmRecovery, VlmUnderstander
from .runtime import Runtime, write_run
from .spotter import Spotter, load_lessons
from .staged_tile import build_process as build_staged_tile
from .staged_tile import unbound_operations
from .vlm import OpenAICompatibleVlm, ScriptedVlm, build_brain_vlm, build_vlm


ROOT = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kxd-ops")
    parser.add_argument("--version", action="store_true")
    sub = parser.add_subparsers(dest="command")

    schema = sub.add_parser("schema", help="print the unified subtask and status fields")
    del schema

    run = sub.add_parser("run", help="plan, simulate, or execute a process")
    run.add_argument("--station", type=Path, default=ROOT / "configs" / "station_m6s_lite.yaml")
    recipe = run.add_mutually_exclusive_group()
    recipe.add_argument("--process", type=Path, default=ROOT / "configs" / "processes" / "tile_replace.yaml")
    recipe.add_argument("--staged-tile", action="store_true", help="use the single-UDP staged tile workflow")
    recipe.add_argument("--install-from-21", action="store_true", help="use the staged installation-only workflow from point 21")
    recipe.add_argument("--install-right", action="store_true", help="use the play_left_arm_right visual recovery workflow")
    recipe.add_argument("--install-right-point21", action="store_true", help="commission only the first left-arm pose")
    run.add_argument("--instruction", default="使用天机 M6S 完成一块瓦片的自主拆装")
    run.add_argument("--mode", choices=("plan", "simulate", "execute"), default="plan")
    run.add_argument("--output", type=Path, default=ROOT / "outputs" / "latest")
    run.add_argument("--scripted-vlm", action="store_true", help="use the deterministic VLM instead of Qwen3-VL")
    run.add_argument("--spotter", action="store_true", help="let execution lead and call the judge only after a confirmed error")

    tools = sub.add_parser("tools", help="list cerebellum tools for the configured arms")
    tools.add_argument("--station", type=Path, default=ROOT / "configs" / "station_m6s_lite.yaml")

    steps = sub.add_parser("steps", help="print the split unscrew schedule")
    del steps
    scenes = sub.add_parser("scenes", help="run ASPIRE, EmbodiedSkills, and RPent scene predicates")
    del scenes
    one = sub.add_parser("step", help="run one taught segment; UDP is released when it finishes")
    one.add_argument("--station", type=Path, default=ROOT / "configs" / "station_m6s_lite.yaml")
    one.add_argument("--name", required=True)
    one.add_argument("--execute", action="store_true")

    preflight = sub.add_parser("tile-check", help="read-only robot check for staged tile bindings")
    preflight.add_argument("--station", type=Path, default=ROOT / "configs" / "station_m6s_lite.yaml")
    preflight.add_argument("--tile-index", type=int, help="number for legacy recipes (install-right selects later from left-camera results)")
    scope = preflight.add_mutually_exclusive_group()
    scope.add_argument("--install-from-21", action="store_true", help="check only the staged installation from point 21")
    scope.add_argument("--install-right", action="store_true", help="check dedicated visual recovery bindings")
    scope.add_argument("--install-right-point21", action="store_true", help="check the isolated point-21 binding only")

    check = sub.add_parser("vlm-check", help="ask Qwen3-VL to judge one image")
    brain = sub.add_parser("brain-check", help="ask Qwen3.8-Flash-Next one sentence")
    brain.add_argument("--station", type=Path, default=ROOT / "configs" / "station_m6s_lite.yaml")
    brain.add_argument("--text", default="你好")
    install_image = sub.add_parser("install-vision-check", help="judge a saved checkpoint JPEG with the brain; no robot motion")
    install_image.add_argument("--station", type=Path, default=ROOT / "configs" / "station_m6s_lite.yaml")
    install_image.add_argument("--kind", choices=tuple(INSTALL_VISION_PROMPTS), required=True)
    install_image.add_argument("--image", type=Path, required=True)
    check.add_argument("--station", type=Path, default=ROOT / "configs" / "station_m6s_lite.yaml")
    check.add_argument("--image", type=Path, action="append", default=[])
    check.add_argument("--prompt-id", default="drill_seated")
    check.add_argument("--prompt", default="判断电钻头是否已经塞进螺孔。")

    args = parser.parse_args(argv)
    if args.command == "steps":
        print(json.dumps(unscrew_steps(), ensure_ascii=False, indent=2))
        return 0
    if args.command == "scenes":
        report = run_catalog()
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["passed"] == report["total"] else 2
    if args.version or args.command is None:
        print(__version__)
        return 0
    if args.command == "schema":
        print(json.dumps({"subtask": SUBTASK_FIELDS, "report": REPORT_FIELDS}, ensure_ascii=False, indent=2))
        return 0
    station = load_yaml(args.station)
    if args.command == "tile-check":
        dedicated = args.install_right or args.install_right_point21
        if dedicated and args.tile_index is not None:
            parser.error("--install-right selects the tile at runtime from left-camera results; omit --tile-index")
        if args.tile_index is not None and args.tile_index <= 0:
            parser.error("--tile-index must be positive")
        robot = station["robot"]
        driver_key = ("install_right_point21_driver" if args.install_right_point21
                      else "install_right_driver" if args.install_right else "tile_stage_driver")
        driver = robot.get(driver_key)
        broker = robot.get("install_right_broker" if dedicated else "tile_stage_broker")
        process = build_staged_tile(install_from_21=args.install_from_21, install_right=args.install_right,
                                    point21_only=args.install_right_point21)
        if dedicated and not (driver and broker):
            reply = {"ok": False, "status": "install_right_unbound",
                     "message": "robot.install_right_driver and robot.install_right_broker must be deployed and configured"}
        else:
            config = {**station, "robot": {**robot, "tile_stage_broker": broker, "tile_stage_ros": args.install_right,
                                          "tile_stage_driver": driver or robot.get("tile_station_probe")}}
            tile_index = None if dedicated else (args.tile_index or 1)
            reply = MarvinRemote(config).tile_stage({"operation": "describe", "tile_index": tile_index})
        supported = reply.get("stages")
        missing = unbound_operations(process, supported if isinstance(supported, dict) else {})
        ready = bool(driver) and reply.get("ok") is True and not missing
        print(json.dumps({**reply, "process_id": process["process_id"], "ready": ready,
                          "unbound_operations": missing}, ensure_ascii=False, indent=2))
        return 0 if ready else 2
    if args.command == "step":
        command = step_command(station, args.name, execute=args.execute)
        if not args.execute:
            print(json.dumps({"step": args.name, "command": command[-1]}, ensure_ascii=False, indent=2))
            return 0
        if not station.get("allow_motion"):
            parser.error("step --execute requires station.allow_motion: true")
        result = MarvinRemote(station)._run(command, timeout=60)
        print((result["stdout"] + result["stderr"])[-1200:])
        return 0 if result["returncode"] == 0 else 2
    if args.command == "brain-check":
        print(build_brain_vlm(station).chat(args.text))
        return 0
    if args.command == "install-vision-check":
        try:
            with args.image.open("rb") as image:
                jpeg = image.read(MAX_JPEG_BYTES + 1)
        except OSError as exc:
            parser.error(str(exc))
        if len(jpeg) > MAX_JPEG_BYTES:
            parser.error("checkpoint JPEG is too large")
        verdict = judge_install_image(build_brain_vlm(station), "execute", args.kind, {},
                                      base64.b64encode(jpeg).decode("ascii"))
        print(json.dumps({"kind": args.kind, "verdict": verdict}, ensure_ascii=False))
        return 2 if verdict == "unknown" else 0
    if args.command == "vlm-check":
        client = build_vlm(station)
        if not isinstance(client, OpenAICompatibleVlm):
            raise SystemExit("station vlm.backend must be vllm or openai")
        if not args.image:
            print(json.dumps(client.health(), ensure_ascii=False, indent=2))
            return 0
        verdict = client.complete(
            args.prompt_id,
            args.prompt,
            [str(path) for path in args.image],
            {},
        )
        print(json.dumps(verdict, ensure_ascii=False, indent=2))
        return 0
    if args.command == "tools":
        print(json.dumps(_tool_summary(station), ensure_ascii=False, indent=2))
        return 0
    if args.install_right and args.mode == "execute":
        if args.scripted_vlm:
            parser.error("--install-right --mode execute requires the real brain image judge")
        if not sys.stdin.isatty():
            parser.error("--install-right --mode execute requires an interactive terminal to choose the tile")
    if (args.install_right or args.install_right_point21) and args.mode == "execute":
        robot = station["robot"]
        driver = "install_right_driver" if args.install_right else "install_right_point21_driver"
        station = {**station, "robot": {**robot, "tile_stage_driver": robot.get(driver),
                                      "tile_stage_ros": args.install_right,
                                      "tile_stage_broker": robot.get("install_right_broker")}}
    staged = args.staged_tile or args.install_from_21 or args.install_right or args.install_right_point21
    process = (build_staged_tile(install_from_21=args.install_from_21, install_right=args.install_right,
                                 point21_only=args.install_right_point21)
               if staged else load_yaml(args.process))
    vlm, brain = _model_clients(station, args.mode, args.scripted_vlm or args.install_right_point21)
    runtime = Runtime(station=station, process=process, mode=args.mode, vlm=vlm, image_brain=brain)
    runtime.on_event = _terminal_tracer()
    if args.install_right and args.mode == "execute":
        runtime.choose_tile = _terminal_tile_chooser(args.output)
    if staged and args.mode == "execute" and station.get("adapter") == "marvin_remote":
        runtime.station_port = MarvinRemote(station)
    if brain is not None and not staged:
        runtime.understander = VlmUnderstander(brain)
        runtime.decomposer = VlmDecomposer(brain)
    if args.spotter:
        runtime.spotter = Spotter(vlm=brain, lessons=load_lessons())
    elif brain is not None:
        runtime.recovery = VlmRecovery(brain)
    try:
        result = runtime.run(args.instruction)
    except PermissionError as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        if staged and runtime.station_port is not None:
            print("中止分段调度，正在撤销当前段的心跳。", file=sys.stderr, flush=True)
            runtime.station_port.stop()
            print("已请求软件停止；请核对机械臂和末端状态，不要直接重跑。", file=sys.stderr)
        return 130
    directory = write_run(result, args.output)
    if (args.install_right or args.install_right_point21) and result["outcome"] == "blocked" and result["reports"]:
        report = result["reports"][-1]
        print(f"{report.subtask_id} 未通过：{report.message or report.status}", file=sys.stderr)
    print(
        json.dumps(
            {
                "outcome": result["outcome"],
                "phases": result["phases"],
                "spotter": result.get("spotter") or {},
                "output": str(directory),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if result["outcome"] in {"completed", "planned"} else 2


def _terminal_tracer():
    """Print live brain thinking/decisions and cerebellum tool calls to stderr."""
    def emit(tag: str, text: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        print(f"[{stamp}] [{tag}] {text}", file=sys.stderr, flush=True)

    def summarize_params(params: dict) -> str:
        parts = []
        for key in ("operation", "arm", "end_effector", "camera", "mode", "program", "offset_mm", "after"):
            if key not in params or params[key] in ("", None):
                continue
            val = params[key]
            if key == "after" and isinstance(val, str) and len(val) > 8:
                val = val[:8]
            parts.append(f"{key}={val}")
        return ", ".join(parts)

    def summarize_obs(obs: dict) -> str:
        if not isinstance(obs, dict):
            return ""
        parts = []
        for key in ("pose_phase", "align_phase", "done", "ready", "inserted", "aligned",
                    "phase_advanced", "align_retry", "align_stop", "target_matched"):
            if key in obs and obs[key] not in (None, False, ""):
                parts.append(f"{key}={obs[key]}")
        if all(type(obs.get(k)) in (int, float) for k in ("lateral_mm", "angle_deg", "gap_mm")):
            parts.append(
                f"err(lat={obs['lateral_mm']:.2f}mm, ang={obs['angle_deg']:.2f}°, gap={obs['gap_mm']:.2f}mm)"
            )
        if type(obs.get("adjustment_mm")) in (int, float) and obs["adjustment_mm"] > 0:
            deg = obs.get("adjustment_deg", 0.0)
            parts.append(f"step({obs['adjustment_mm']:.2f}mm/{deg:.2f}°)")
        if isinstance(obs.get("candidates"), list):
            parts.append(f"candidates={len(obs['candidates'])}")
        if obs.get("operation_feedback"):
            parts.append(f"feedback={obs['operation_feedback']}")
        return " | ".join(parts)

    def on_event(kind: str, data: dict) -> None:
        if kind == "brain_understand":
            emit("大脑|理解",
                 f"mode={data.get('mode')} process={data.get('process_id')} "
                 f"选砖={data.get('tile_selection')} model={data.get('model')} 指令={data.get('instruction')!r}")
        elif kind == "brain_decompose":
            emit("大脑|分解",
                 f"共 {data.get('count')} 个子任务 ({data.get('first')} -> {data.get('last')}) "
                 f"decomposer={data.get('decomposer')}")
        elif kind == "brain_preflight":
            if data.get("status") == "checking":
                emit("大脑|预检", f"正在校验机器人驱动与 {data.get('stage_count')} 个阶段绑定...")
            else:
                model = data.get("brain_model")
                emit("大脑|预检",
                     f"驱动校验通过 ({data.get('stage_count')} 阶段)" + (f"，大脑视觉模型={model}" if model else ""))
        elif kind == "brain_schedule":
            hole = f" hole={data['hole']}" if data.get("hole") else ""
            emit("大脑|调度",
                 f"▶ {data.get('stage_id')} (attempt {data.get('attempt')}) "
                 f"[{data.get('arm')}/{data.get('end_effector')} kind={data.get('stage_kind')}{hole}] "
                 f"目标：{data.get('goal')}")
        elif kind == "brain_precondition":
            emit("大脑|前置", f"{data.get('stage_id')} 前置不满足：{data.get('reason')}")
        elif kind == "cerebellum_call":
            role = "控制" if data.get("motion") else "感知" if data.get("component") == "perception" else "规划"
            p = summarize_params(data.get("params") or {})
            emit(f"小脑|{role}调用", f"{data.get('stage_id')} -> {data.get('tool')}({p})")
        elif kind == "cerebellum_result":
            role = "感知" if data.get("component") == "perception" else "规划" if data.get("component") == "planning" else "控制"
            obs_text = summarize_obs(data.get("observations") or {})
            msg = data.get("message") or ""
            tail = " | ".join(x for x in (obs_text, msg) if x)
            emit(f"小脑|{role}返回",
                 f"{data.get('stage_id')} <- {data.get('tool')} "
                 f"[{data.get('phase')}/{data.get('status')} {data.get('elapsed_s', 0.0):.2f}s]"
                 + (f" {tail}" if tail else ""))
        elif kind == "brain_vlm_call":
            emit("大脑|VLM调用",
                 f"{data.get('stage_id')} -> {data.get('model')} prompt={data.get('prompt')} "
                 f"({data.get('image_bytes', 0)} bytes)")
        elif kind == "brain_vlm_result":
            conf = data.get("confidence")
            conf_text = f"{conf:.2f}" if isinstance(conf, (int, float)) else str(conf)
            reason = data.get("reason") or ""
            emit("大脑|VLM判断",
                 f"{data.get('stage_id')} <- {data.get('model')} prompt={data.get('prompt')} "
                 f"verdict={data.get('verdict')} conf={conf_text} ({data.get('elapsed_s', 0.0):.2f}s)"
                 + (f" 理由：{reason}" if reason else ""))
        elif kind == "skill_decision":
            emit("大脑|决策", f"{data.get('stage_id')} [{data.get('decision')}] {data.get('reason')}")
        elif kind == "brain_completion":
            mark = "✓" if data.get("phase") in {"success", "planned"} else "✗"
            msg = f" ({data['message']})" if data.get("message") else ""
            emit("大脑|验收",
                 f"{mark} {data.get('stage_id')} -> {data.get('phase')}/{data.get('status')} "
                 f"(attempt {data.get('attempt')}){msg}")
        elif kind == "brain_recovery":
            affected = data.get("affected_subtasks") or []
            preserved = data.get("preserved_subtasks") or []
            model_note = (f" model={data.get('model')}:{data.get('model_action')}"
                          if data.get("model") else "")
            emit("大脑|恢复",
                 f"{data.get('stage_id')} action={data.get('action')} reason={data.get('reason')}{model_note} "
                 f"(保留已完成 {len(preserved)} 段，影响后续 {len(affected)} 段)")

    return on_event


def _terminal_tile_chooser(output: Path):
    preview_number = 0

    def choose(candidates: list[dict], jpeg: bytes | None) -> int | None:
        nonlocal preview_number
        if jpeg is not None:
            preview_number += 1
            path = output / f"left-tile-candidates-{preview_number}.jpg"
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(jpeg)
            except OSError as exc:
                print(f"无法保存左腕结果图：{exc}", file=sys.stderr)
                return None
            print(f"左腕编号结果图：{path.resolve()}", file=sys.stderr)
        allowed = {candidate["index"] for candidate in candidates}
        if not candidates:
            print("本次未获取到可用瓦片编号。", file=sys.stderr)
        for item in candidates:
            label = json.dumps(item.get("label") or "", ensure_ascii=False)
            print(f"  {item['index']}  {label}", file=sys.stderr)
        while True:
            prompt = ("请选择左腕结果图中的瓦片编号（0=重新识别，q=退出）："
                      if candidates else "输入 0 重新识别，或 q 退出：")
            print(prompt, end="", file=sys.stderr, flush=True)
            try:
                raw = input().strip()
            except EOFError:
                return None
            if raw.lower() == "q":
                return None
            try:
                index = int(raw)
            except ValueError:
                index = -1
            if index == 0 or index in allowed:
                return index
            print("请输入当前结果图中的编号。", file=sys.stderr)

    return choose


def _model_clients(station: dict, mode: str, scripted: bool):
    """Plan and simulate stay on the script. Execute splits brain text and Qwen3-VL."""
    if scripted or mode != "execute":
        return ScriptedVlm(_seat_script()), None
    return build_vlm(station), build_brain_vlm(station)


def _seat_script() -> dict[str, list[dict]]:
    return {
        "drill_seated": [
            {
                "seated": False,
                "offset_mm": {"x": 2, "y": 0, "z": 0},
                "confidence": 0.42,
                "reason": "钻头还在孔外",
            },
            {
                "seated": True,
                "offset_mm": {"x": 0, "y": 0, "z": 0},
                "confidence": 0.9,
                "reason": "钻头已进入螺孔",
            },
        ]
    }


def _tool_summary(station: dict) -> dict:
    from .cerebellum import build_registry

    registry = build_registry()
    return {
        "station_id": station.get("station_id"),
        "arms": station.get("arms"),
        "allow_motion": bool(station.get("allow_motion")),
        "tools": {
            component: [spec.name for spec in registry.for_component(component)]
            for component in ("perception", "planning", "control")
        },
    }


if __name__ == "__main__":
    raise SystemExit(main())
