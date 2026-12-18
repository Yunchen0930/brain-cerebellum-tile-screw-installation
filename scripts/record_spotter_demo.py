"""Record a Spotter-style side-by-side demo and save one video.

The left panel is the lift policy alone. The right panel keeps the same
motion until two screener flags, then asks Qwen3.8-Flash-Next to judge and
repairs in place. The on-screen clock is simulation time, not the model's
waiting time.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kxd_ops.config import load_yaml
from kxd_ops.vlm import build_brain_vlm

import robosuite as suite


FPS = 20
PANEL_W = 480
PANEL_H = 360
FONT = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 18)
FONT_SM = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 15)
OUT = ROOT / "outputs" / "demos" / "spotter_brain.mp4"
META = ROOT / "outputs" / "demos" / "spotter_brain.json"


def make_env():
    env = suite.make(
        env_name="Lift",
        robots="Panda",
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names="frontview",
        camera_heights=PANEL_H,
        camera_widths=PANEL_W,
        ignore_done=True,
        control_freq=FPS,
    )
    obs = env.reset()
    if isinstance(obs, tuple):
        obs = obs[0]
    return env, obs


def copy_state(source, target):
    target.sim.set_state(source.sim.get_state())
    target.sim.forward()
    obs = target._get_observations()
    return obs


def view(obs) -> np.ndarray:
    image = np.asarray(obs["frontview_image"])
    return np.ascontiguousarray(image[::-1])


def step_toward(env, obs, target: np.ndarray, grip: float):
    eef = np.asarray(obs["robot0_eef_pos"], dtype=float)
    action = np.zeros(7, dtype=float)
    action[:3] = np.clip((target - eef) * 8.0, -1.0, 1.0)
    action[-1] = grip
    obs, _, _, _ = env.step(action)
    return obs


def cube_target(obs, z_offset: float) -> np.ndarray:
    target = np.asarray(obs["cube_pos"], dtype=float).copy()
    target[2] = float(target[2] + z_offset)
    return target


def ask_brain() -> dict:
    station = load_yaml(ROOT / "configs" / "station_m6s_lite.yaml")
    brain = build_brain_vlm(station)
    understood = brain.complete(
        "understand",
        json.dumps(
            {
                "process_id": "cube_lifting",
                "keywords": ["方块"],
                "instruction": "把红色方块抬离桌面",
            },
            ensure_ascii=False,
        ),
        [],
        {},
    )
    judged = brain.complete(
        "recover",
        json.dumps(
            {
                "subtask_id": "lift_cube",
                "status": "perception_failed",
                "message": "夹爪已经闭合，方块仍停在桌面上，末端在方块上方约 2 cm。",
                "lesson": "抓空时只重试当前段，手先下降 2 cm 再闭合，不要重置场景。",
            },
            ensure_ascii=False,
        ),
        [],
        {},
    )
    return {
        "model": brain.model,
        "base_url": brain.base_url,
        "enable_thinking": brain.enable_thinking,
        "understand": understood,
        "judge": judged,
    }


def paint(left, right, caption: str, clock_s: float, speed: int, lanes: list[tuple[bool, bool, bool]], cursor: int, total: int) -> np.ndarray:
    width = PANEL_W * 2 + 36
    height = PANEL_H + 210
    canvas = Image.new("RGB", (width, height), (16, 18, 22))
    draw = ImageDraw.Draw(canvas)
    canvas.paste(Image.fromarray(left), (12, 42))
    canvas.paste(Image.fromarray(right), (PANEL_W + 24, 42))
    clock = f"{int(clock_s // 60):02d}:{clock_s % 60:04.1f}"
    speed_text = f"  ×{speed}" if speed > 1 else ""
    clock_text = clock + speed_text
    clock_width = draw.textbbox((0, 0), clock_text, font=FONT)[2]
    draw.text((12, 8), "策略单独执行", font=FONT, fill=(232, 236, 240))
    draw.text((PANEL_W + 24, 8), "策略 + Spotter", font=FONT, fill=(232, 236, 240))
    draw.text((PANEL_W + 210, 10), "Qwen3.8-Flash-Next", font=FONT_SM, fill=(176, 186, 198))
    draw.text((width - 12 - clock_width, 8), clock_text, font=FONT, fill=(246, 213, 107))
    top = PANEL_H + 52
    labels = ("执行", "筛查", "裁判")
    colors = ((61, 220, 151), (245, 165, 36), (106, 168, 255))
    span = PANEL_W * 2
    for row, (label, color) in enumerate(zip(labels, colors)):
        y = top + row * 22
        draw.text((12, y), label, font=FONT_SM, fill=color)
        draw.rectangle((70, y + 4, 70 + span, y + 16), fill=(38, 42, 48))
        for index, bits in enumerate(lanes[: cursor + 1]):
            if not bits[row]:
                continue
            x = 70 + int(index * span / max(1, total))
            draw.rectangle((x, y + 4, x + 3, y + 16), fill=color)
    draw.rectangle((12, height - 78, width - 12, height - 12), fill=(28, 32, 38))
    draw.text((22, height - 64), caption[:88], font=FONT, fill=(244, 246, 248))
    return np.array(canvas)


def main() -> None:
    brain = ask_brain()
    reason = str(brain["judge"].get("reason") or brain["judge"].get("action") or "")
    action = str(brain["judge"].get("action") or "retry")
    left_env, left_obs = make_env()
    right_env, right_obs = make_env()
    right_obs = copy_state(left_env, right_env)
    frames: list[np.ndarray] = []
    lanes: list[tuple[bool, bool, bool]] = []
    clock = 0.0
    script = [
        ("approach", 40, 2, "执行靠近方块。筛查尚未发现异常。", (True, False, False), "both"),
        ("miss", 24, 1, "筛查 ✗ 夹爪在方块上方闭合。第一次标记，先不叫大脑。", (True, True, False), "both"),
        ("lift_empty", 20, 1, "筛查 ✗ 连续第二次抓空。现在才把这一段交给大脑。", (True, True, False), "both"),
        ("judge", 24, 1, f"裁判 {action}：{reason}", (False, False, True), "right"),
        ("repair", 78, 1, "修复：张开，下降到方块，再闭合，然后交回执行。", (True, False, False), "right"),
        ("verify", 36, 1, "复核：右边方块被抬离桌面，左边方块还在桌上。", (True, True, False), "right"),
    ]
    total = sum(steps // speed for _, steps, speed, *_rest in script)
    try:
        for name, steps, speed, caption, bits, who in script:
            for index in range(steps):
                left_obs = move(left_env, left_obs, name if who == "both" else "hold_high", index, "left")
                right_obs = move(right_env, right_obs, name, index, "right")
                clock += 1.0 / FPS
                if index % speed:
                    continue
                lanes.append(bits)
                frames.append(paint(view(left_obs), view(right_obs), caption, clock, speed, lanes, len(lanes) - 1, total))
        left_z = float(np.asarray(left_obs["cube_pos"])[2])
        right_z = float(np.asarray(right_obs["cube_pos"])[2])
    finally:
        left_env.close()
        right_env.close()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(OUT, frames, fps=FPS, codec="libx264", quality=8)
    META.write_text(
        json.dumps({"brain": brain, "left_cube_z": left_z, "right_cube_z": right_z, "frames": len(frames)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"frames {len(frames)} left_z {left_z:.3f} right_z {right_z:.3f} video {OUT}")


def move(env, obs, phase: str, index: int, side: str):
    cube = np.asarray(obs["cube_pos"], dtype=float)
    eef = np.asarray(obs["robot0_eef_pos"], dtype=float)
    if phase == "approach":
        return step_toward(env, obs, cube_target(obs, 0.12), -1.0)
    if phase == "miss":
        return step_toward(env, obs, cube_target(obs, 0.055), 1.0)
    if phase == "lift_empty":
        target = eef.copy()
        target[2] = max(float(eef[2]), float(cube[2]) + 0.20)
        return step_toward(env, obs, target, 1.0)
    if phase == "hold_high":
        target = eef.copy()
        target[2] = max(float(eef[2]), float(cube[2]) + 0.20)
        return step_toward(env, obs, target, 1.0)
    if phase == "judge":
        return step_toward(env, obs, eef, 1.0 if side == "left" else -1.0)
    if phase == "repair":
        if side == "left":
            return step_toward(env, obs, eef, 1.0)
        if index < 8:
            return step_toward(env, obs, eef, -1.0)
        if index < 52:
            return step_toward(env, obs, cube_target(obs, 0.01), -1.0)
        return step_toward(env, obs, cube_target(obs, 0.0), 1.0)
    if phase == "verify":
        if side == "left":
            return step_toward(env, obs, eef, 1.0)
        return step_toward(env, obs, cube_target(obs, 0.18), 1.0)
    return obs


if __name__ == "__main__":
    main()
