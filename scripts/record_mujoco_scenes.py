"""Record the four checked scenes in MuJoCo and write one video.

ASPIRE scenes use robosuite's Panda environments. The EmbodiedSkills basket
task and the RPent bowl task are MuJoCo models of those same predicates,
because the LIBERO assets are not installed.
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

import robosuite as suite


FPS = 20
WIDTH = 480
HEIGHT = 360
OUTPUT = Path(__file__).resolve().parents[1] / "outputs" / "mujoco" / "scene_process.mp4"


def caption(frame: np.ndarray, text: str) -> np.ndarray:
    image = Image.fromarray(np.ascontiguousarray(frame))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, image.width, 36), fill=(0, 0, 0))
    draw.text((8, 8), text, fill=(255, 255, 255))
    return np.array(image)


def robosuite_env(name: str, robots, configuration: str | None = None):
    kwargs = dict(
        env_name=name,
        robots=robots,
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names="frontview",
        camera_heights=HEIGHT,
        camera_widths=WIDTH,
        reward_shaping=True,
        ignore_done=True,
        control_freq=FPS,
    )
    if configuration:
        kwargs["env_configuration"] = configuration
    env = suite.make(**kwargs)
    obs = env.reset()
    if isinstance(obs, tuple):
        obs = obs[0]
    return env, obs


def frame_of(obs: dict) -> np.ndarray:
    image = np.asarray(obs["frontview_image"])
    return image[::-1]


def clip_delta(delta: np.ndarray) -> np.ndarray:
    return np.clip(delta * 6.0, -1.0, 1.0)


def record_lift(frames: list[np.ndarray]) -> None:
    env, obs = robosuite_env("Lift", "Panda")
    closed_for = 0
    lifting = False
    try:
        for step in range(160):
            eef = np.asarray(obs["robot0_eef_pos"], dtype=float)
            cube = np.asarray(obs["cube_pos"], dtype=float)
            target = cube.copy()
            if not lifting:
                target[2] = cube[2] + (0.10 if np.linalg.norm(eef[:2] - cube[:2]) > 0.025 else 0.0)
                if np.linalg.norm(eef - cube) < 0.035:
                    closed_for += 1
                if closed_for > 12:
                    lifting = True
            else:
                target[2] = cube[2] + 0.18
            action = np.zeros(7)
            action[:3] = clip_delta(target - eef)
            action[-1] = 1.0 if closed_for > 4 or lifting else -1.0
            obs, _, _, _ = env.step(action)
            if step % 2 == 0:
                frames.append(caption(frame_of(obs), "ASPIRE  cube_lifting  Lift the cube clear of the table"))
    finally:
        env.close()


def record_handover(frames: list[np.ndarray]) -> None:
    env, obs = robosuite_env("TwoArmHandover", ["Panda", "Panda"], "single-arm-opposed")
    try:
        for step in range(120):
            action = np.zeros(env.action_spec[0].shape[0])
            # Reach inward, then the second arm reaches toward the first.
            phase = step / 120.0
            action[0] = 0.4 if phase < 0.45 else -0.1
            action[2] = 0.35 if phase < 0.3 else -0.15
            action[-1] = -1.0 if phase < 0.55 else 1.0
            if action.shape[0] >= 14:
                action[7] = -0.3 if phase > 0.4 else 0.2
                action[9] = 0.25
                action[-1] = 1.0 if phase > 0.7 else -1.0
            obs, _, _, _ = env.step(action)
            if step % 2 == 0:
                frames.append(caption(frame_of(obs), "ASPIRE  two_arm_handover  Hand the hammer to the other arm"))
    finally:
        env.close()


def render_model(xml: str, poses: dict[str, np.ndarray], text: str, count: int, frames: list[np.ndarray]) -> None:
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
    names = list(poses)
    start = np.array([data.joint(name).qpos.copy() for name in names])
    goal = np.array([poses[name] for name in names])
    try:
        for step in range(count):
            blend = min(1.0, step / max(1, count - 20))
            for index, name in enumerate(names):
                qpos = (1.0 - blend) * start[index] + blend * goal[index]
                qpos[3:] = start[index][3:]
                data.joint(name).qpos[:] = qpos
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera="view")
            frames.append(caption(renderer.render(), text))
        for _ in range(20):
            mujoco.mj_step(model, data)
            renderer.update_scene(data, camera="view")
            frames.append(caption(renderer.render(), text))
    finally:
        renderer.close()


BASKET_XML = """
<mujoco>
  <visual>
    <global offwidth="480" offheight="360"/>
  </visual>
  <worldbody>
    <light pos="0 0 1.6" dir="0 0 -1"/>
    <geom type="plane" size="1 1 0.1" rgba="0.85 0.85 0.85 1"/>
    <body name="basket" pos="0.25 0 0">
      <geom type="box" size="0.14 0.14 0.015" pos="0 0 0.015" rgba="0.45 0.32 0.18 1"/>
      <geom type="box" size="0.14 0.012 0.06" pos="0 0.128 0.06" rgba="0.45 0.32 0.18 1"/>
      <geom type="box" size="0.14 0.012 0.06" pos="0 -0.128 0.06" rgba="0.45 0.32 0.18 1"/>
      <geom type="box" size="0.012 0.14 0.06" pos="0.128 0 0.06" rgba="0.45 0.32 0.18 1"/>
      <geom type="box" size="0.012 0.14 0.06" pos="-0.128 0 0.06" rgba="0.45 0.32 0.18 1"/>
    </body>
    <body name="soup" pos="-0.25 0.12 0.04">
      <freejoint name="soup"/>
      <geom type="box" size="0.035 0.035 0.035" mass="0.1" rgba="0.75 0.15 0.15 1"/>
    </body>
    <body name="sauce" pos="-0.25 -0.12 0.05">
      <freejoint name="sauce"/>
      <geom type="cylinder" size="0.03 0.045" mass="0.1" rgba="0.9 0.45 0.1 1"/>
    </body>
    <camera name="view" pos="0.85 -0.75 0.62" xyaxes="0.7 0.72 0 -0.35 0.34 0.87"/>
  </worldbody>
</mujoco>
"""

BOWL_XML = """
<mujoco>
  <visual>
    <global offwidth="480" offheight="360"/>
  </visual>
  <worldbody>
    <light pos="0 0 1.6" dir="0 0 -1"/>
    <geom type="plane" size="1 1 0.1" rgba="0.9 0.9 0.92 1"/>
    <body name="plate" pos="0.2 0 0.01">
      <geom type="cylinder" size="0.12 0.01" rgba="0.75 0.75 0.8 1"/>
    </body>
    <body name="bowl" pos="-0.25 0.05 0.04">
      <freejoint name="bowl"/>
      <geom type="cylinder" size="0.045 0.025" mass="0.08" rgba="0.2 0.45 0.75 1"/>
    </body>
    <camera name="view" pos="0.8 -0.7 0.55" xyaxes="0.7 0.72 0 -0.32 0.32 0.89"/>
  </worldbody>
</mujoco>
"""


def free_pose(x: float, y: float, z: float) -> np.ndarray:
    pose = np.zeros(7)
    pose[:3] = (x, y, z)
    pose[3] = 1.0
    return pose


def record_basket(frames: list[np.ndarray]) -> None:
    # The first placement misses, matching the local retry, then both objects enter the basket.
    render_model(
        BASKET_XML,
        {"soup": free_pose(0.05, 0.22, 0.05), "sauce": free_pose(-0.25, -0.12, 0.05)},
        "EmbodiedSkills  libero_10  soup misses the basket",
        50,
        frames,
    )
    render_model(
        BASKET_XML,
        {"soup": free_pose(0.22, 0.04, 0.06), "sauce": free_pose(0.28, -0.04, 0.07)},
        "EmbodiedSkills  libero_10  soup and sauce are in the basket",
        70,
        frames,
    )


def record_bowl(frames: list[np.ndarray]) -> None:
    render_model(
        BOWL_XML,
        {"bowl": free_pose(0.2, 0.0, 0.06)},
        "RPent  libero_goal_lan  set the bowl onto the plate",
        80,
        frames,
    )


def main() -> None:
    frames: list[np.ndarray] = []
    record_lift(frames)
    record_handover(frames)
    record_basket(frames)
    record_bowl(frames)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(OUTPUT, frames, fps=FPS, codec="libx264", quality=8)
    print(f"frames {len(frames)} seconds {len(frames) / FPS:.1f} video {OUTPUT}")


if __name__ == "__main__":
    main()
