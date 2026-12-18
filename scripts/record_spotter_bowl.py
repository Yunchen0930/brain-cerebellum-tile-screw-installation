"""Record the bowl-on-plate task with a Panda arm and dish-shaped models.

The bowl is an open vessel and the plate is a shallow dish with a rim.
Both sit on the robosuite table. The left arm leaves the bowl beside the
plate. The right arm asks Qwen3.8-Flash-Next after two flags, then sets
the bowl onto the plate.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from kxd_ops.config import load_yaml
from kxd_ops.vlm import build_brain_vlm
from record_spotter_demo import copy_state, paint

import robosuite
from robosuite.environments.manipulation.lift import Lift
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import TableArena
from robosuite.models.objects import MujocoXMLObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import array_to_string


FPS = 20
PANEL_W = 480
PANEL_H = 360
ASSET = ROOT / "assets" / "bowl_plate"
OUT = ROOT / "outputs" / "demos" / "spotter_bowl.mp4"
META = ROOT / "outputs" / "demos" / "spotter_bowl.json"


def write_surface(path: Path, loop: list[tuple[float, float]], segments: int = 72) -> None:
    """Revolve a closed cross-section. The loop walks with the material on the left."""
    verts: list[tuple[float, float, float]] = []
    for radius, height in loop:
        for index in range(segments):
            angle = 2.0 * np.pi * index / segments
            verts.append((radius * np.cos(angle), radius * np.sin(angle), height))
    faces: list[tuple[int, int, int]] = []
    count = len(loop)
    for ring in range(count):
        nxt_ring = (ring + 1) % count
        for index in range(segments):
            nxt = (index + 1) % segments
            a = ring * segments + index
            b = nxt_ring * segments + index
            c = ring * segments + nxt
            d = nxt_ring * segments + nxt
            faces.append((a + 1, b + 1, c + 1))
            faces.append((c + 1, b + 1, d + 1))
    lines = [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in verts]
    lines.extend(f"f {a} {b} {c}" for a, b, c in faces)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_assets() -> None:
    ASSET.mkdir(parents=True, exist_ok=True)
    write_surface(
        ASSET / "bowl.obj",
        [
            (0.000, 0.006),
            (0.000, 0.004),
            (0.022, 0.005),
            (0.034, 0.016),
            (0.042, 0.034),
            (0.046, 0.046),
            (0.038, 0.044),
            (0.028, 0.030),
            (0.016, 0.014),
            (0.000, 0.010),
        ],
    )
    write_surface(
        ASSET / "plate.obj",
        [
            (0.000, 0.010),
            (0.055, 0.011),
            (0.078, 0.016),
            (0.092, 0.026),
            (0.100, 0.024),
            (0.100, 0.008),
            (0.070, 0.004),
            (0.000, 0.004),
        ],
    )
    (ASSET / "bowl.xml").write_text(
        """
<mujoco model="bowl">
  <asset>
    <mesh file="bowl.obj" name="bowl_mesh"/>
    <material name="bowl_mat" rgba="0.12 0.32 0.68 1" specular="0.55" shininess="0.45"/>
  </asset>
  <worldbody>
    <body>
      <body name="object">
        <geom type="mesh" mesh="bowl_mesh" material="bowl_mat" group="1" contype="0" conaffinity="0"/>
        <geom type="cylinder" size="0.030 0.016" pos="0 0 0.018" group="0" density="300" friction="1.4 0.2 0.01" margin="0.002" solimp="0.95 0.99 0.001" solref="0.01 1" rgba="0.12 0.32 0.68 0"/>
      </body>
      <site name="bottom_site" pos="0 0 0" size="0.004" rgba="0 0 0 0"/>
      <site name="top_site" pos="0 0 0.044" size="0.004" rgba="0 0 0 0"/>
      <site name="horizontal_radius_site" pos="0.04 0.04 0" size="0.004" rgba="0 0 0 0"/>
    </body>
  </worldbody>
</mujoco>
""".strip()
        + "\n",
        encoding="utf-8",
    )
    (ASSET / "plate.xml").write_text(
        """
<mujoco model="plate">
  <asset>
    <mesh file="plate.obj" name="plate_mesh"/>
    <material name="plate_mat" rgba="0.90 0.90 0.88 1" specular="0.45" shininess="0.35"/>
  </asset>
  <worldbody>
    <body>
      <body name="object">
        <geom type="mesh" mesh="plate_mesh" material="plate_mat" group="1" contype="0" conaffinity="0"/>
        <geom type="cylinder" size="0.098 0.008" pos="0 0 0.010" group="0" density="800" friction="1.2 0.2 0.01" margin="0.002" solimp="0.95 0.99 0.001" solref="0.01 1" rgba="0.9 0.9 0.88 0"/>
      </body>
      <site name="bottom_site" pos="0 0 0" size="0.004" rgba="0 0 0 0"/>
      <site name="top_site" pos="0 0 0.022" size="0.004" rgba="0 0 0 0"/>
      <site name="horizontal_radius_site" pos="0.08 0.08 0" size="0.004" rgba="0 0 0 0"/>
    </body>
  </worldbody>
</mujoco>
""".strip()
        + "\n",
        encoding="utf-8",
    )


class BowlPlateEnv(Lift):
    """Panda table with a free bowl and a fixed dish."""

    def _load_model(self):
        ManipulationEnv._load_model(self)
        xpos = self.robots[0].robot_model.base_xpos_offset["table"](self.table_full_size[0])
        self.robots[0].robot_model.set_base_xpos(xpos)
        arena = TableArena(
            table_full_size=self.table_full_size,
            table_friction=self.table_friction,
            table_offset=self.table_offset,
        )
        arena.set_origin([0, 0, 0])
        self.bowl = MujocoXMLObject(
            str(ASSET / "bowl.xml"),
            name="bowl",
            joints=[dict(type="free", damping="0.2")],
            obj_type="all",
            duplicate_collision_geoms=False,
        )
        self.plate = MujocoXMLObject(
            str(ASSET / "plate.xml"),
            name="plate",
            joints=None,
            obj_type="all",
            duplicate_collision_geoms=False,
        )
        plate = self.plate.get_obj()
        plate.set("pos", array_to_string(self.table_offset + np.array([0.16, 0.06, 0.0])))
        self.model = ManipulationTask(
            mujoco_arena=arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=[self.bowl, self.plate],
        )

    def _setup_references(self):
        ManipulationEnv._setup_references(self)
        self.bowl_body_id = self.sim.model.body_name2id(self.bowl.root_body)

    def _setup_observables(self):
        return ManipulationEnv._setup_observables(self)

    def _reset_internal(self):
        ManipulationEnv._reset_internal(self)
        pose = np.array([-0.04, -0.02, self.table_offset[2] + 0.02, 1.0, 0.0, 0.0, 0.0])
        self.sim.data.set_joint_qpos(self.bowl.joints[0], pose)

    def reward(self, action=None):
        return 0.0

    def _check_success(self):
        return False

    def visualize(self, vis_settings):
        ManipulationEnv.visualize(self, vis_settings)


def make_env():
    env = BowlPlateEnv(
        robots="Panda",
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        use_object_obs=False,
        camera_names="frontview",
        camera_heights=PANEL_H,
        camera_widths=PANEL_W,
        ignore_done=True,
        control_freq=FPS,
        initialization_noise={"magnitude": 0.0, "type": "uniform"},
        reward_shaping=False,
    )
    obs = env.reset()
    if isinstance(obs, tuple):
        obs = obs[0]
    return env, obs


def view(obs) -> np.ndarray:
    image = np.asarray(obs["frontview_image"])
    return np.ascontiguousarray(image[::-1])


def step_toward(env, obs, target: np.ndarray, grip: float):
    eef = np.asarray(obs["robot0_eef_pos"], dtype=float)
    action = np.zeros(env.action_dim, dtype=float)
    action[:3] = np.clip((target - eef) * 8.0, -1.0, 1.0)
    action[-1] = grip
    obs, _, _, _ = env.step(action)
    return obs


def bowl_pos(env) -> np.ndarray:
    return np.array(env.sim.data.body_xpos[env.bowl_body_id], dtype=float)


def plate_pos(env) -> np.ndarray:
    return env.table_offset + np.array([0.16, 0.06, 0.02])


def ask_brain() -> dict:
    station = load_yaml(ROOT / "configs" / "station_m6s_lite.yaml")
    brain = build_brain_vlm(station)
    understood = brain.complete(
        "understand",
        json.dumps(
            {
                "process_id": "libero_goal_lan",
                "keywords": ["碗", "盘子"],
                "instruction": "用机械臂把碗放到盘子上",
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
                "subtask_id": "place_bowl",
                "status": "completion_failed",
                "message": "机械臂把碗放在盘子旁边，碗没有落在盘面上。",
                "lesson": "放偏时只重试当前段，把碗移到盘子中心再松开，不要重置场景。",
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
        "task": "用机械臂把碗放到盘子上",
        "understand": understood,
        "judge": judged,
    }


def move(env, obs, phase: str, index: int, side: str):
    bowl = bowl_pos(env)
    plate = plate_pos(env)
    table_z = float(env.table_offset[2])
    eef = np.asarray(obs["robot0_eef_pos"], dtype=float)
    beside = plate.copy()
    beside[1] += 0.12
    if phase == "approach":
        target = bowl.copy()
        target[2] += 0.12
        return step_toward(env, obs, target, -1.0)
    if phase == "descend":
        target = bowl.copy()
        target[2] += 0.0
        return step_toward(env, obs, target, -1.0)
    if phase == "grasp":
        target = bowl.copy()
        target[2] += 0.0
        return step_toward(env, obs, target, 1.0)
    if phase == "lift":
        target = bowl.copy()
        target[2] += 0.16
        return step_toward(env, obs, target, 1.0)
    if phase == "carry_miss":
        target = beside.copy()
        target[2] = table_z + 0.18
        return step_toward(env, obs, target, 1.0)
    if phase == "drop_miss":
        target = beside.copy()
        target[2] = table_z + 0.05
        return step_toward(env, obs, target, 1.0 if index < 40 else -1.0)
    if phase in {"flag", "judge", "hold"} or (side == "left" and phase in {"regrasp", "place", "release"}):
        parked = eef.copy()
        parked[2] = max(float(eef[2]), table_z + 0.22)
        return step_toward(env, obs, parked, -1.0)
    if phase == "regrasp":
        target = bowl.copy()
        target[2] += 0.12 if index < 24 else 0.01
        return step_toward(env, obs, target, -1.0 if index < 36 else 1.0)
    if phase == "place":
        target = plate.copy()
        target[2] = table_z + (0.18 if index < 24 else 0.06)
        return step_toward(env, obs, target, 1.0)
    if phase == "release":
        target = plate.copy()
        target[2] = table_z + (0.05 if index < 16 else 0.20)
        return step_toward(env, obs, target, 1.0 if index < 16 else -1.0)
    return step_toward(env, obs, eef, -1.0)


def main() -> None:
    write_assets()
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
        ("approach", 36, 2, "Panda 靠近碗。筛查尚未发现异常。", (True, False, False), "both"),
        ("descend", 28, 1, "执行把夹爪降到碗壁两侧。", (True, False, False), "both"),
        ("grasp", 24, 1, "执行闭合夹爪，把碗拿起来。", (True, False, False), "both"),
        ("lift", 24, 1, "执行把碗抬离桌面。", (True, False, False), "both"),
        ("carry_miss", 40, 2, "执行把碗送向盘子，但停在盘沿外侧。", (True, False, False), "both"),
        ("drop_miss", 52, 1, "筛查 ✗ 碗落在盘子旁边。第一次标记，先不叫大脑。", (True, True, False), "both"),
        ("flag", 16, 1, "筛查 ✗ 连续第二次，碗仍在盘外。现在才交给大脑。", (True, True, False), "both"),
        ("judge", 24, 1, f"裁判 {action}：{reason}", (False, False, True), "right"),
        ("regrasp", 64, 1, "修复：重新夹起这只碗。", (True, False, False), "right"),
        ("place", 48, 1, "修复：把碗移到盘子中心。", (True, False, False), "right"),
        ("release", 36, 1, "复核：右边的碗在盘子上，左边的碗还在盘外。", (True, True, False), "right"),
    ]
    total = sum(steps // speed for _, steps, speed, *_rest in script)
    try:
        for name, steps, speed, caption, bits, who in script:
            for index in range(steps):
                left_obs = move(left_env, left_obs, name if who == "both" else "hold", index, "left")
                right_obs = move(right_env, right_obs, name, index, "right")
                clock += 1.0 / FPS
                if index % speed:
                    continue
                lanes.append(bits)
                frames.append(
                    paint(view(left_obs), view(right_obs), caption, clock, speed, lanes, len(lanes) - 1, total)
                )
            print(
                name,
                "L",
                np.round(bowl_pos(left_env), 3),
                "R",
                np.round(bowl_pos(right_env), 3),
                "grip",
                np.round(right_obs["robot0_gripper_qpos"], 3),
            )
        left_bowl = bowl_pos(left_env)
        right_bowl = bowl_pos(right_env)
        plate = plate_pos(left_env)
    finally:
        left_env.close()
        right_env.close()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(OUT, frames, fps=FPS, codec="libx264", quality=8)
    META.write_text(
        json.dumps(
            {
                "brain": brain,
                "frames": len(frames),
                "left_bowl": left_bowl.tolist(),
                "right_bowl": right_bowl.tolist(),
                "plate": plate.tolist(),
                "robosuite": robosuite.__version__,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"frames {len(frames)} left {np.round(left_bowl, 3)} right {np.round(right_bowl, 3)} plate {np.round(plate, 3)} video {OUT}"
    )


if __name__ == "__main__":
    main()
