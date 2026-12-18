"""Move through twenty-four taught points.

Points 1 to 8 move only the left arm. From point 9 both arms move together.
After point 14 the left arm holds while the right arm moves, the gripper
opening goes to 840, then the left arm returns before the remaining points.
Point 4 keeps the taught orientation and shifts 2 mm against the result
image's red arrow. The flange then travels in a straight line to point 5.
Point 5 holds for 2 seconds at gripper opening 920. Point 7 is the point 6
flange raised 40 mm straight up, reached by a flange line. Exit holds the
joints measured at that moment and stays in position mode.
"""
import argparse
import importlib.util
import json
import select
import sys
import time
import uuid
from pathlib import Path

import numpy as np

from xrobotoolkit_teleop.hardware.interface.marvin import MarvinInterface
from xrobotoolkit_teleop.hardware.interface.rgd_serial import RgdSerial
from xrobotoolkit_teleop.utils.marvin_model import build_marvin_urdf, default_sdk_root, joint_limits

LEFT_PORT = "/dev/serial/by-id/usb-FTDI_FT232R_USB_UART_BG02Q6HZ-if00-port0"
LEFT_SOLO_DEG = np.array([
    [35.339, -26.423, 75.855, -70.703, -123.404, 1.532, -15.790],
    [19.589, -42.595, 82.963, -86.761, -137.043, 1.591, -4.084],
    [36.585, -64.080, 71.159, -67.318, -150.038, 11.807, 2.898],
    [40.939, -66.945, 71.026, -61.030, -153.423, 12.041, 1.680],
    [43.476, -67.989, 72.612, -60.221, -154.903, 7.334, 0.330],
    [40.637, -74.614, 85.745, -60.606, -165.100, 6.395, -6.555],
    [39.501, -74.617, 86.093, -62.367, -165.212, 5.730, -6.377],
    [40.873, -67.671, 73.920, -63.708, -155.521, 5.823, 1.183],
    [39.704, -67.376, 74.270, -65.371, -155.526, 5.373, 1.502],
    [33.644, -75.938, 89.480, -69.986, -164.510, 3.406, -6.333],
    [3.086, -44.305, 84.995, -108.166, -147.241, -56.941, -14.668],
    [-115.026, -11.523, 148.104, -117.647, -84.416, -43.461, 2.538],
    [-132.458, 38.124, 147.240, -132.618, -71.839, 8.777, 65.826],
    [-145.469, 59.652, 151.764, -118.111, -78.436, 20.082, 77.119],
    [-148.942, 68.151, 153.172, -113.304, -81.966, 21.575, 79.959],
    [-152.576, 71.644, 154.957, -102.769, -81.005, 20.450, 75.791],
    [-154.776, 72.134, 157.028, -98.168, -83.527, 18.189, 73.622],
    [-156.570, 69.996, 157.569, -103.499, -88.681, 20.213, 77.054],
    [-150.827, 55.293, 156.849, -124.692, -94.822, 17.596, 86.289],
    [-151.718, 62.149, 155.036, -109.384, -82.515, 19.110, 78.981],
    [-119.405, 10.669, 143.007, -136.639, -87.978, 4.742, 43.059],
    [-123.333, 29.437, 171.500, -100.180, -126.275, 34.017, 52.164],
    [26.387, -43.797, 24.869, -63.451, -122.257, 51.307, 17.721],
    [-26.010, -39.409, 24.043, -135.481, -114.050, -10.201, 65.145],
    [-13.198, -14.611, 50.247, -126.452, -103.195, 3.733, 49.003],
    [26.387, -43.797, 24.869, -63.451, -122.257, 51.307, 17.721],
], dtype=float)
# None keeps the gripper as it is. Opening 1000 is open and 0 is closed.
LEFT_SOLO_GRIP = [
    None, (914, 1000), None, (914, 830), (914, 920), (914, 920),
    (914, 920), (914, 920), (914, 920), (902, 920),
    (902, 920), (902, 920), (-1, 886), (-1, 886), (36, 886), (4, 881), (4, 881),
    (4, 840), None, (36, 1000), None, (4, 1000), (4, 1000),
    (4, 1000), (4, 1000), (4, 1000),
]
# None keeps the right arm at the joints it already holds.
RIGHT_DEG = [None] * 10 + [
    [-158.510, -51.730, 80.496, -69.550, 6.159, -13.227, -5.905],
    [-171.500, -45.356, 104.653, -117.642, 2.494, -14.218, -12.216],
    [-126.754, -74.154, 95.412, -97.350, 0.144, -19.448, 17.950],
    [-97.720, -68.466, 91.305, -101.046, 29.013, -13.419, 35.535],
    [-83.842, -62.793, 82.783, -96.190, 34.797, -9.523, 33.678],
    [-74.756, -70.467, 76.367, -89.941, 30.954, -1.975, 24.150],
    [-63.679, -77.651, 72.438, -79.361, 27.172, -3.402, 16.764],
    [-63.679, -77.651, 72.438, -79.361, 27.172, -3.402, 16.764],
    [-63.679, -77.651, 72.438, -79.361, 27.172, -3.402, 16.764],
    [-63.679, -77.651, 72.438, -79.361, 27.172, -3.402, 16.764],
    [-63.679, -77.651, 72.438, -79.361, 27.172, -3.402, 16.764],
    [-63.679, -77.651, 72.438, -79.361, 27.172, -3.402, 16.764],
    None, None, None, None,
]
# The last point replaces the last None. Points 1–10 keep the right arm still.
# From point 11 the right arm follows these joints. None holds the last pose.
RIGHT_RETURN_INDEX = 26
# RIGHT_RETURN_DEG = np.array(
#     [-74.756, -70.467, 76.367, -89.941, 30.954, -1.975, 24.150], dtype=float)
RIGHT_RETURN_DEG = np.array(
    [-79.180, -70.720, 74.840, -99.994, 15.723, 0.545, 13.401], dtype=float)
# Right arm waits here while the left arm faces and seats the lower hole.
# Perception still looks from RIGHT_RETURN_DEG.
RIGHT_LOWER_STANDBY_DEG = np.array(
    [-81.806, -66.797, 77.589, -101.305, 15.960, -0.410, 16.417], dtype=float)
RIGHT_DEG[-1] = RIGHT_RETURN_DEG.tolist()
# Tile 4 facing joints from grasp_drill.py. That tile is the middle of the
# second row, so it uses the ordinary standoff, not the edge-tile joints.
# The upper tip stops 17 mm outside; the lower tip stops 18 mm.
UPPER_FACE_DEG = np.array(
    [-54.552, -99.356, 66.039, -99.004, 13.775, 57.860, -33.842], dtype=float)
LOWER_FACE_DEG = np.array(
    [-61.114, -96.088, 62.739, -100.850, 12.999, 54.578, -33.582], dtype=float)
LAST_UPPER_FACE_DEG = np.array(
    [-50.793, -96.858, 67.851, -96.069, 26.209, 57.476, -36.215], dtype=float)
DRILL_TIP_IN_FLANGE_M = np.array([0.003, 0.006, 0.154], dtype=float)
DRILL_OUTSIDE_M = 0.018
UPPER_DRILL_OUTSIDE_M = 0.017
DRILL_SPIN_SEC = 6.0
DRILL_SPIN_FEED_M = 0.0112
DRILL_UNWIND_SEC = 0.3
# Right-camera hole shifts. Red is pose +X, green is pose +Y toward the lower hole.
RIGHT_UPPER_RED_M = 0.0025
RIGHT_UPPER_GREEN_M = -0.0075
RIGHT_LOWER_RED_M = 0.001
RIGHT_LOWER_GREEN_M = -0.005
SCREW1_APPROACH_DEG = np.array(
    [43.798, -61.914, 63.634, -44.875, -139.008, 24.285, -7.012], dtype=float)
SCREW1_GRASP_DEG = np.array(
    [47.787, -64.722, 62.156, -40.089, -140.556, 24.732, -4.436], dtype=float)
SCREW1_GRASP_LIFT_M = 0.0003
SCREW1_GRASP_GREEN_M = 0.0
SCREW1_POST_GRASP_DEG = np.array([
    [46.096, -63.732, 62.411, -42.472, -140.422, 24.244, -4.281],
    [44.801, -62.996, 62.785, -44.371, -140.369, 23.842, -3.837],
    [43.707, -62.416, 63.096, -46.155, -140.402, 23.390, -3.281],
    [42.885, -62.091, 63.379, -47.727, -140.506, 22.843, -2.700],
    [40.819, -61.431, 64.080, -51.277, -141.034, 21.666, -1.237],
], dtype=float)
SCREW1_POST_GRASP_OPENING = 489
SCREW1_LIFT_M = 0.040
LEFT_LOWER_FACE_DEG = np.array(
    [1.730, -72.302, 0.310, -102.660, -111.632, -0.006, 86.002], dtype=float)
# Visited only on the way back, before the taught point 22.
RETURN_BEFORE_22_DEG = np.array(
    [-29.094, -33.957, 24.270, -142.129, -129.349, 10.630, 75.776], dtype=float)
LOWER_INSERT_DEG = np.array(
    [12.229, -54.849, -2.646, -109.302, -95.697, -0.063, 69.723], dtype=float)
POINT5_PAUSE_SEC = 2.0
POINT5_AFTER_OPENING = 920
POINT5_DROP_M = 0.002
POINT5_MIN_OPENING = 846
POINT4_INDEX = 4
POINT4_AGAINST_RED_M = 0.002
# Result-image red arrow is bench +X. Left hole to mid hole in the left-arm
# base, 50 mm apart, from the 20261123_054001 workbench image.
_RED_MM = np.array([-0.51, -2.00, -49.96], dtype=float)
LEFT_RED_IN_BASE = _RED_MM / np.linalg.norm(_RED_MM)
GRIP_FORCE = 99
GRIP_ROTATE_FORCE = 99
GRIP_ROTATE_SPEED = 50
GRIP_ROTATION_TOL_DEG = 50
GRIP_OPENING_TOL = 50
LEFT_SPEED_DEG_S = 15.0
LEFT_ACCEL_DEG_S2 = 20.0
LEFT_SPEED_RATIO = 15
LINE_TO_INDEX = 5
POINT6_INDEX = 6
POINT9_INDEX = 9
# Points 6 through 9 ignore their taught joints. Each rises 3 mm from the
# previous point along the left-arm base, as a flange line with orientation held.
POINT6_LIFT_M = 0.003
# Point 10 rises 50 mm from the arrived point 9. The orientation is the
# taught point 9 flange, not the point 5 orientation carried by the 3 mm rises.
LINE_67_INDEX = 10
POINT7_LIFT_M = 0.050
LINE_VEL_MM_S = 20.0
# The short vertical lines move at half of LINE_VEL_MM_S.
POINT47_VEL_MM_S = 10.0
GRASP_LIFT_VEL_MM_S = 10.0
SPIN_FEED_SEC = 1.8
LINE_ACC_MM_S2 = 40.0
SCREW_LOOK_INDEX = 23
# Points 1–22 stay in the list but do not run. Motion starts at the screw look.
# The right arm stays still until point 11, then follows RIGHT_DEG.
START_INDEX = 1
END_INDEX = 26
# After the look pose and perception, move here before planning the screw grasp.
SCREW_READY_DEG = np.array(
    [47.892, -47.616, 30.878, -61.935, -124.264, 34.144, 13.170], dtype=float)
LEFT_EYE = Path("/home/ubuntu/marvin/手眼标定/data/d405_left_262622271854_k02/result.json")
LEFT_TRIGGER = "/kexuedao/left_arm/image_perception/trigger"
LEFT_RESULT = "/kexuedao/left_arm/image_perception/result"
RIGHT_EYE = Path("/home/ubuntu/marvin/手眼标定/data/d405_right_262622275009_k02/result.json")
RIGHT_TRIGGER = "/kexuedao/right_arm/image_perception/trigger"
RIGHT_RESULT = "/kexuedao/right_arm/image_perception/result"
RIGHT_CHOICE_IMAGE = Path("/tmp/play_right_tiles.jpg")
SCREW_IDS = ("left", "mid", "right", "side_left", "side_right")
# Finger-notch center in the flange frame. The notch opens along flange +Z, toward the screw cap.
# Opening and rotation do not move it. The kinematic 87 mm tool length is not included.

GRASP_IN_FLANGE_M = np.array([0.0, 0.063, 0.162])
# Left-base gravity is +Y, so straight up is -Y.
LEFT_UP_IN_BASE = np.array([0.0, -1.0, 0.0])
# Perception is the hole. The notch stops SCREW_LENGTH_M above it:
# 60 mm above the hole, descend DESCEND_M, then lift 30 mm after closing.
APPROACH_ABOVE_M = 0.060
DESCEND_M = 0.023
LIFT_M = 0.030
SCREW_LENGTH_M = APPROACH_ABOVE_M - DESCEND_M
SCREW_HOLD_OPENING = 480
SCREW4_CLOSE_OPENING = 480
SCREW1_CLOSE_OPENING = 485
SCREW4_POST_GRASP_OPENING = 466
SCREW4_GRASP_PAUSE_SEC = 1.0
GRASP_ATTEMPTS = 3
SCREW4_GRASP_LIFT_M = 0.0004
SCREW4_GRASP_GREEN_M = 0.0
SCREW4_GRASP_RED_M = 0.001
SCREW4_POST_GRASP_LIFT_M = 0.040
SCREW4_DEG = np.array([
    [49.727, -47.762, 38.812, -56.314, -122.328, 27.582, 4.597],
    [52.063, -51.141, 39.865, -52.361, -122.162, 26.216, 3.466],
    [50.871, -50.891, 40.129, -52.737, -121.685, 27.933, 3.328],
    [50.379, -50.318, 40.224, -53.481, -121.526, 27.901, 3.254],
    [48.825, -49.421, 40.968, -56.194, -122.210, 27.279, 4.637],
    [47.147, -47.808, 41.437, -59.214, -122.330, 26.999, 5.719],
    [36.030, -41.569, 49.271, -74.458, -125.541, 24.449, 10.928],
    [6.147, -10.193, 57.301, -113.454, -97.938, 3.306, 10.420],
    [-3.867, 12.292, 39.871, -143.338, -76.585, -3.567, 18.276],
    [-11.797, -34.311, 21.494, -128.685, -102.317, -14.954, 50.075],
    [-22.206, -49.313, 27.244, -139.376, -98.139, 5.500, 86.776],
    [-2.598, -72.705, -3.287, -99.827, -114.978, 5.353, 85.192],
], dtype=float)
SCREW4_LIFT_INDEX = 6
SCREW4_GRIP = (
    [(4, 1000), (4, 1000)]
    + [(4, SCREW4_POST_GRASP_OPENING)] * 5
    + [(rotation, SCREW4_POST_GRASP_OPENING) for rotation in (3, 4, 4, 4, 4)]
)
TILE_LOOK_INDEX = 10
# After the upper screw, the gripper opens and the arm returns to the facing joints.
TILE_RETREAT_DEG = np.array(SCREW4_DEG[-1], dtype=float, copy=True)
TILE_SPIN_DEG = 4800
TILE_INSERT_PAUSE_SEC = 2.0
TILE_OPEN_PAUSE_SEC = 1.0
TILE_RESULT_DIR = Path("/home/ubuntu/ganzhi/kexuedao_deploy_20261111/data/result_images")
TILE_CHOICE_IMAGE = Path("/tmp/play_left_tiles.jpg")
INSERT_SCREW_LENGTH_M = 0.035
INSERT_GREEN_M = -0.003
# Applied to the perceived upper hole before facing and insertion use it.
UPPER_HOLE_GREEN_M = 0.0020
UPPER_HOLE_RED_M = -0.0018
UPPER_FACE_GREEN_M = -0.004
LOWER_FACE_GREEN_M = -0.002
LOWER_INSERT_GREEN_M = -0.0085
LOWER_INSERT_RED_M = -0.002
INSERT_RED_PITCH_DEG = -1.5
# One roll about the hole axis. Flange +Y, the 63 mm finger offset, lands on the
# red arrow, so the gripper body is horizontal. Flange +Z stays on the hole axis.
INSERT_ROLL_DEG = -90.0
INSERT_SPIN_FEED_M = 0.007
LOWER_INSERT_SPIN_FEED_M = 0.006
# Align before the insert, 25 mm further outside the insert point. The notch is then 60 mm out.
ALIGN_BEFORE_INSERT_M = 0.025
# After the red/green shift, travel this far along the screw axis to the insert point.
INSERT_AFTER_ALIGN_M = 0.029
LOWER_INSERT_AFTER_ALIGN_M = 0.0285
# After align, the upper hole shifts on green and red. The lower hole shifts too.
POST_ALIGN_GREEN_M = -0.0003
POST_ALIGN_RED_M = 0.0018    # 上孔对准后的塞入位置沿红箭头正方向
LOWER_POST_ALIGN_RED_M = 0.002  # 下孔对准后的塞入位置沿红箭头正方向
LOWER_POST_ALIGN_GREEN_M = 0.0010 # 下孔对准后的塞入位置沿绿色箭头正方向
# Near-hole visual servo. One step stays small; a larger error is taken over several looks.
ALIGN_MAX_STEPS = 12
ALIGN_UNSTABLE_RETRIES = 3
ALIGN_STEP_M = 0.005
# Screw-tip rotation can swing the flange much farther than the tip moves.
ALIGN_FLANGE_STEP_M = 0.005
ALIGN_STEP_DEG = 4.0
LOWER_ALIGN_STEP_DEG = 5.0
ALIGN_ABORT_LATERAL_MM = 12.0
ALIGN_ABORT_ANGLE_DEG = 15.0
ALIGN_ABORT_GAP_MM = 35.0
ALIGN_SEAT_GAP_MM = 3.0
ALIGN_VEL_MM_S = 5.0
ALIGN_ACC_MM_S2 = 20.0


class AlignAbort(Exception):
    """Vision align gave up cleanly; stop without a traceback dump."""


# One align trigger already re-grabs inside the camera node. Do not multiply that here.
ALIGN_RESULT_TIMEOUT_S = 45.0
ALIGN_BUSY_BACKOFF_S = 0.4
# Result-image axes are red +X, green +Y, blue +Z. Green runs from the tag toward the tile.
SIDE_LEFT_INDEX = 4
SIDE_LEFT_GREEN_M = -0.003
LEFT_INDEX = 1
LEFT_GREEN_M = -0.016
LEFT_Z_CCW_DEG = 7.0
LEFT_DESCEND_M = 0.032


def half_rotate_speed(speed):
    """Half of the normal rotation speed, still inside the gripper's 1..100 range."""
    return max(1, int(speed) // 2)


def segment_seconds(start_deg, end_deg):
    delta = np.deg2rad(float(np.max(np.abs(np.asarray(end_deg) - np.asarray(start_deg)))))
    return max(
        0.8,
        1.875 * delta / np.deg2rad(LEFT_SPEED_DEG_S),
        np.sqrt((10. / np.sqrt(3.)) * delta / np.deg2rad(LEFT_ACCEL_DEG_S2)),
    )


def blend(fraction):
    t = float(np.clip(fraction, 0., 1.))
    return t ** 3 * (10. - 15. * t + 6. * t * t)


def check_limits(lower, upper):
    low = np.rad2deg(lower)
    high = np.rad2deg(upper)
    for index, row in enumerate(LEFT_SOLO_DEG, 1):
        if np.any(row < low[:7]) or np.any(row > high[:7]):
            raise ValueError(f"左臂第 {index} 点超出关节限位")
    for index, row in enumerate(RIGHT_DEG, 1):
        if row is None:
            continue
        joints = np.asarray(row, dtype=float)
        if np.any(joints < low[7:]) or np.any(joints > high[7:]):
            raise ValueError(f"右臂第 {index} 点超出关节限位")
    for name, row in (
            ("上孔正对", UPPER_FACE_DEG),
            ("下孔正对", LOWER_FACE_DEG),
            ("最后一块上孔正对", LAST_UPPER_FACE_DEG),
            ("下孔左臂正对时右臂", RIGHT_LOWER_STANDBY_DEG)):
        if np.any(row < low[7:]) or np.any(row > high[7:]):
            raise ValueError(f"{name}超出右臂关节限位")
    for name, row in (
            ("第 1 号接近位", SCREW1_APPROACH_DEG),
            ("第 1 号抓取位", SCREW1_GRASP_DEG),
            ("下螺丝孔正对", LEFT_LOWER_FACE_DEG),
            ("下螺丝孔塞入", LOWER_INSERT_DEG)):
        if np.any(row < low[:7]) or np.any(row > high[:7]):
            raise ValueError(f"{name}超出左臂关节限位")
    if np.any(SCREW_READY_DEG < low[:7]) or np.any(SCREW_READY_DEG > high[:7]):
        raise ValueError("抓取准备位超出左臂关节限位")
    for index, row in enumerate(SCREW4_DEG, 1):
        if np.any(row < low[:7]) or np.any(row > high[:7]):
            raise ValueError(f"第 4 号螺钉示教第 {index} 点超出左臂关节限位")
    if np.any(TILE_RETREAT_DEG < low[:7]) or np.any(TILE_RETREAT_DEG > high[:7]):
        raise ValueError("塞入后退出位超出左臂关节限位")


def traj_code(state):
    """Planner state byte: 0 idle, 1 receiving, 2 received, 3 or more running."""
    if isinstance(state, (bytes, bytearray)):
        return int(state[0]) if state else 0
    if isinstance(state, str):
        return ord(state) if state else 0
    return int(state)


def load_left_kine(sdk_root):
    """Left arm of M6S-Lite CCS-615, tool frame removed."""
    sdk_root = Path(sdk_root)
    spec = importlib.util.spec_from_file_location("fx_kine_left_line", sdk_root / "SDK_PYTHON/fx_kine.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    kine = module.Marvin_Kine()
    kine.log_switch(0)
    config_path = sdk_root / "CommonConfig/M6S-Lite-CCS-615-AB-NN.MvKDCfg"
    config = kine.load_config(arm_type=0, config_path=str(config_path))
    if not config or not kine.initial_kine(
            robot_type=config["TYPE"][0], dh=config["DH"][0],
            pnva=config["PNVA"][0], j67=config["BD"][0]) or not kine.remove_tool_kine():
        raise RuntimeError(f"左臂运动学初始化失败：{config_path}")
    return kine


def load_right_kine(sdk_root):
    """Right arm of M6S-Lite CCS-615, tool frame removed."""
    sdk_root = Path(sdk_root)
    spec = importlib.util.spec_from_file_location("fx_kine_right_holes", sdk_root / "SDK_PYTHON/fx_kine.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    kine = module.Marvin_Kine()
    kine.log_switch(0)
    config_path = sdk_root / "CommonConfig/M6S-Lite-CCS-615-AB-NN.MvKDCfg"
    config = kine.load_config(arm_type=1, config_path=str(config_path))
    if not config or not kine.initial_kine(
            robot_type=config["TYPE"][1], dh=config["DH"][1],
            pnva=config["PNVA"][1], j67=config["BD"][1]) or not kine.remove_tool_kine():
        raise RuntimeError(f"右臂运动学初始化失败：{config_path}")
    return kine


def pose_from_xyz_quat(xyz, quat_xyzw):
    x, y, z, w = [float(value) for value in quat_xyzw]
    norm = float(np.sqrt(x * x + y * y + z * z + w * w))
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("螺钉姿态四元数无效")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    rotation = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = np.asarray(xyz, dtype=float)
    return pose


def load_left_eye(path=LEFT_EYE):
    """Left-wrist camera in the flange frame. Translation is metres."""
    with open(path) as stream:
        eye = json.load(stream)
    if eye.get("camera") != "wrist_cam" or eye.get("mode") != "eye_in_hand":
        raise ValueError(f"{path} 不是左腕眼在手上的标定")
    matrix = np.asarray(eye["T_flange_cam"]["matrix"], dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(f"{path} 的 T_flange_cam 不是有限 4x4")
    return matrix


def load_right_eye(path=RIGHT_EYE):
    """Right-wrist camera in the flange frame. Translation is metres."""
    with open(path) as stream:
        eye = json.load(stream)
    if eye.get("camera") != "wrist_cam" or eye.get("mode") != "eye_in_hand":
        raise ValueError(f"{path} 不是右腕眼在手上的标定")
    matrix = np.asarray(eye["T_flange_cam"]["matrix"], dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(f"{path} 的 T_flange_cam 不是有限 4x4")
    return matrix


def flange_from_joints(kine, joints_deg, label="左臂"):
    """Flange pose in metres. The tool length has already been removed."""
    matrix = np.asarray(kine.fk([float(value) for value in joints_deg]), dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise RuntimeError(f"{label}正解失败")
    matrix[:3, 3] /= 1000.0
    return matrix


def grasp_point(flange_m):
    """Contact center of the fingers, in metres in the arm base."""
    flange = np.asarray(flange_m, dtype=float)
    return flange[:3, 3] + flange[:3, :3] @ GRASP_IN_FLANGE_M


def flange_for_grasp(screw_pose):
    """Flange pose with the tip notch on the screw and flange +Z facing the cap.

    The screw +Z points into the bench, so matching it aims the notch at the cap.
    """
    screw = np.asarray(screw_pose, dtype=float)
    goal = np.array(screw, copy=True)
    goal[:3, 3] = screw[:3, 3] - screw[:3, :3] @ GRASP_IN_FLANGE_M
    return goal


def hover_above(grasp_flange, clearance_m):
    """Same notch orientation, shifted straight up in the left-arm base."""
    pose = np.array(grasp_flange, dtype=float, copy=True)
    pose[:3, 3] = pose[:3, 3] + LEFT_UP_IN_BASE * float(clearance_m)
    return pose


def screw1_grasp_pose(kine, hole_pose):
    """Taught screw-1 grasp, then any lift and green-arrow shift still configured."""
    taught = flange_from_joints(kine, SCREW1_GRASP_DEG)
    lifted = hover_above(taught, SCREW1_GRASP_LIFT_M)
    return shift_flange_along_hole_green(lifted, hole_pose, SCREW1_GRASP_GREEN_M)


def screw1_vertical_joints(kine):
    """Return the last post-grasp adjustment and its 40 mm vertical lift."""
    pre_lift_joints = np.asarray(SCREW1_POST_GRASP_DEG[-1], dtype=float)
    pre_lift = flange_from_joints(kine, pre_lift_joints)
    lifted = hover_above(pre_lift, SCREW1_LIFT_M)
    lift_joints = solve_left_flange(kine, lifted, pre_lift_joints)
    if lift_joints is None:
        raise RuntimeError(
            f"第 1 号螺钉抓取后调整位竖直上升 "
            f"{SCREW1_LIFT_M * 1000:.0f} mm 的逆解失败")
    return pre_lift_joints, lift_joints


def pitch_against_green(hole_pose, pitch_deg=INSERT_RED_PITCH_DEG):
    """Rotate about the red axis. Positive degrees lift the screw against green.

    The hole center stays where it is. A positive angle tilts hole +Z toward
    the reverse of the green arrow.
    """
    angle = np.deg2rad(float(pitch_deg))
    pitch = np.eye(4)
    cosine, sine = np.cos(angle), np.sin(angle)
    pitch[1, 1] = pitch[2, 2] = cosine
    pitch[1, 2] = -sine
    pitch[2, 1] = sine
    return np.asarray(hole_pose, dtype=float) @ pitch


def spin_about_screw(screw_pose, roll_deg):
    """Rotate the fingers around the screw axis. Flange +Z still faces the cap."""
    angle = np.deg2rad(float(roll_deg))
    spin = np.eye(4)
    spin[0, 0] = spin[1, 1] = np.cos(angle)
    spin[0, 1] = -np.sin(angle)
    spin[1, 0] = np.sin(angle)
    return np.asarray(screw_pose, dtype=float) @ spin


def shift_along_hole(pose, distance_m):
    """Translate along hole +Z. Positive distance goes into the tile."""
    shifted = np.array(pose, dtype=float, copy=True)
    axis = shifted[:3, 2]
    norm = float(np.linalg.norm(axis))
    if not np.isfinite(norm) or norm < 1e-8:
        raise RuntimeError("孔轴无效")
    shifted[:3, 3] = shifted[:3, 3] + axis / norm * float(distance_m)
    return shifted


def shift_along_red(pose, distance_m):
    """Move a hole along the result image's red arrow, pose +X."""
    shifted = np.array(pose, dtype=float, copy=True)
    direction = shifted[:3, 0]
    norm = float(np.linalg.norm(direction))
    if not np.isfinite(norm) or norm < 1e-8:
        raise RuntimeError("孔姿态的红箭头无效")
    shifted[:3, 3] = shifted[:3, 3] + direction / norm * float(distance_m)
    return shifted


def shift_along_green(pose, distance_m=SIDE_LEFT_GREEN_M):
    """Move a hole along the result image's green arrow, bench +Y.

    A negative distance is the reverse of that arrow.
    """
    shifted = np.array(pose, dtype=float, copy=True)
    direction = shifted[:3, 1]
    norm = float(np.linalg.norm(direction))
    if not np.isfinite(norm) or norm < 1e-8:
        raise RuntimeError("孔姿态的绿箭头无效")
    shifted[:3, 3] = shifted[:3, 3] + direction / norm * float(distance_m)
    return shifted


def shift_flange_along_hole_arrow(flange, hole_pose, column, distance_m, arrow_name):
    """Move a flange along one hole arrow. Negative distance is the reverse."""
    direction = np.asarray(hole_pose, dtype=float)[:3, column]
    norm = float(np.linalg.norm(direction))
    if not np.isfinite(norm) or norm < 1e-8:
        raise RuntimeError(f"孔姿态的{arrow_name}无效")
    shifted = np.array(flange, dtype=float, copy=True)
    shifted[:3, 3] = shifted[:3, 3] + direction / norm * float(distance_m)
    return shifted


def shift_flange_along_hole_green(flange, hole_pose, distance_m):
    """Move a flange along the hole's green arrow. Negative distance is the reverse."""
    return shift_flange_along_hole_arrow(flange, hole_pose, 1, distance_m, "绿箭头")


def shift_flange_along_hole_red(flange, hole_pose, distance_m):
    """Move a flange along the hole's red arrow. Negative distance is the reverse."""
    return shift_flange_along_hole_arrow(flange, hole_pose, 0, distance_m, "红箭头")


def adjust_right_upper_hole(pose):
    """Shift the right camera's upper hole 2 mm along +red and 7 mm against green."""
    return shift_along_green(shift_along_red(pose, RIGHT_UPPER_RED_M), RIGHT_UPPER_GREEN_M)


def adjust_right_lower_hole(pose):
    """Shift the right camera's lower hole 1 mm along +red and 5 mm against green."""
    return shift_along_green(shift_along_red(pose, RIGHT_LOWER_RED_M), RIGHT_LOWER_GREEN_M)


def screw_in_base(flange_m, flange_cam, camera_pose):
    return np.asarray(flange_m, dtype=float) @ np.asarray(flange_cam, dtype=float) @ np.asarray(camera_pose, dtype=float)


def ordered_screws(payload):
    """Five workbench holes in the fixed drawing order, numbered from 1."""
    if not payload.get("ok"):
        raise RuntimeError(f"左相机没有给出螺钉：{payload.get('error') or payload}")
    found = {}
    for item in payload.get("items") or []:
        name = item.get("id")
        if item.get("ok") and name in SCREW_IDS:
            found[name] = item
    missing = [name for name in SCREW_IDS if name not in found]
    if missing:
        raise RuntimeError("左相机螺钉不全：" + ", ".join(missing))
    return [(index, name, found[name]) for index, name in enumerate(SCREW_IDS, 1)]


def xyzabc_text(kine, pose_m):
    mat = np.array(pose_m, dtype=float, copy=True)
    mat[:3, 3] *= 1000.0
    pose = kine.mat4x4_to_xyzabc(mat.tolist())
    if not pose or len(pose) != 6:
        raise RuntimeError("螺钉位姿不能转成 XYZABC")
    return ", ".join(f"{float(value):.2f}" for value in pose)


def solve_left_flange(kine, pose_m, reference_deg):
    """IK the flange pose near the live left-arm joints. Returns degrees or None."""
    reference = [float(value) for value in np.asarray(reference_deg, dtype=float).reshape(7)]
    if abs(reference[3]) < 0.5:
        raise RuntimeError("逆解参考的第 4 关节接近 0")
    ik_type = kine.ik.__func__.__globals__["FX_InvKineSolvePara"]
    target = np.array(pose_m, dtype=float, copy=True)
    target[:3, 3] *= 1000.0
    problem = ik_type()
    problem.set_input_ik_target_tcp(target.reshape(-1).tolist())
    problem.set_input_ik_ref_joint(reference)
    problem.set_input_ik_zsp_type(0)
    solved = kine.ik(problem)
    if (not solved or solved.get_output_is_out_range() or solved.get_output_is_jnt_exd()
            or any(solved.get_output_is_deg())):
        return None
    joints = [float(value) for value in solved.get_output_ret_joint()]
    if len(joints) != 7 or not np.isfinite(joints).all() or abs(joints[3]) < 0.5:
        return None
    check = flange_from_joints(kine, joints)
    pose = np.asarray(pose_m, dtype=float)
    cosine = np.clip((np.trace(check[:3, :3].T @ pose[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)
    if (np.linalg.norm(check[:3, 3] - pose[:3, 3]) > 0.002
            or np.rad2deg(np.arccos(cosine)) > 1.0):
        return None
    return np.asarray(joints, dtype=float)


def solve_vertical_grasp(kine, screw_pose, reference_deg, progress=None, descend_m=DESCEND_M):
    """Aim the notch at the cap and pick a finger roll the left arm can reach.

    The detected workbench orientation can put the flange below the workspace.
    Turning around the screw axis lifts the flange without turning the notch away.
    """
    reference = np.asarray(reference_deg, dtype=float).reshape(7)
    best = None
    for index, roll in enumerate(range(0, 360, 5)):
        if progress is not None and index % 8 == 0:
            progress()
        on_hole = flange_for_grasp(spin_about_screw(screw_pose, roll))
        contact = hover_above(on_hole, APPROACH_ABOVE_M - float(descend_m))
        approach = hover_above(on_hole, APPROACH_ABOVE_M)
        lifted = hover_above(contact, LIFT_M)
        approach_joints = solve_left_flange(kine, approach, reference)
        if approach_joints is None:
            continue
        contact_joints = solve_left_flange(kine, contact, approach_joints)
        if contact_joints is None:
            continue
        lift_joints = solve_left_flange(kine, lifted, contact_joints)
        if lift_joints is None:
            continue
        cost = (
            float(np.max(np.abs(approach_joints - reference))),
            float(np.max(np.abs(contact_joints - approach_joints))),
        )
        if best is None or cost < best[0]:
            best = (
                cost, contact, approach, lifted,
                approach_joints, contact_joints, lift_joints, roll,
            )
    if best is None:
        return None
    return best[1:]


def read_left_perception(progress, trigger, modes, waiting, node_name,
                         trigger_topic=None, result_topic=None, arm_name="左相机",
                         interface=None, request_id=None, timeout_s=None,
                         republish_busy=False):
    """Trigger one camera detection. progress() keeps the arm heartbeat.

    The interface lease covers the time ROS spends inside one spin. That can
    exceed the 1 s joint-command watchdog while the camera is detecting.
    """
    from contextlib import nullcontext
    lease = interface.keeping_heartbeat() if interface is not None else nullcontext()
    lease.__enter__()
    try:
        import rclpy
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from std_msgs.msg import String

        trigger_topic = trigger_topic or LEFT_TRIGGER
        result_topic = result_topic or LEFT_RESULT
        context = Context()
        rclpy.init(context=context)
        node = Node(node_name, context=context)
        executor = SingleThreadedExecutor(context=context)
        executor.add_node(node)
        try:
            latest = {}

            def save(message):
                latest["payload"] = json.loads(message.data)

            node.create_subscription(String, result_topic, save, 10)
            publisher = node.create_publisher(String, trigger_topic, 10)
            started = time.monotonic()
            # Align passes one budget that already covers the camera's three grabs.
            # Other triggers keep the previous subscriber and result limits.
            if timeout_s is None:
                subscribe_deadline = started + 20.
                result_deadline = started + 20. + 30.
            else:
                subscribe_deadline = started + min(20., float(timeout_s))
                result_deadline = started + float(timeout_s)

            def lost(message):
                if request_id is not None:
                    raise AlignAbort(message)
                raise RuntimeError(message)

            while time.monotonic() < subscribe_deadline and publisher.get_subscription_count() < 1:
                progress()
                executor.spin_once(timeout_sec=0.05)
            if publisher.get_subscription_count() < 1:
                lost(f"{arm_name}没有连上，没有收到结果。先在感知目录执行 ./start_vision.sh")
            seen = latest.get("payload")
            publisher.publish(String(data=trigger))
            print(waiting, flush=True)
            while time.monotonic() < result_deadline:
                progress()
                executor.spin_once(timeout_sec=0.05)
                payload = latest.get("payload")
                if payload is None or payload is seen:
                    continue
                status = perception_reply_status(payload, modes, request_id)
                if status == "ignore":
                    continue
                if status == "busy" and republish_busy:
                    print(f"{arm_name}正忙，保持当前位姿，稍后再问一次。", flush=True)
                    nap_until = time.monotonic() + ALIGN_BUSY_BACKOFF_S
                    while time.monotonic() < nap_until and time.monotonic() < result_deadline:
                        progress()
                        executor.spin_once(timeout_sec=0.05)
                    if time.monotonic() >= result_deadline:
                        break
                    seen = payload
                    publisher.publish(String(data=trigger))
                    continue
                if status == "busy":
                    return payload
                return payload
            lost(f"{arm_name}没有返回结果")
        finally:
            executor.shutdown()
            node.destroy_node()
            rclpy.shutdown(context=context)
    finally:
        lease.__exit__(*sys.exc_info())


def read_left_workbench(progress, interface=None):
    """Trigger one left-camera workbench detection."""
    return read_left_perception(
        progress, "workbench", ("workbench", "screws", "holes"),
        "已触发左相机 workbench，等待 5 个孔位姿。", "play_left_screws",
        interface=interface)


def ask_number(progress, upper, prompt, allow_zero=False):
    print(prompt, flush=True)
    allowed = {str(number) for number in range(1, upper + 1)}
    if allow_zero:
        allowed.add("0")
    while True:
        progress()
        ready, _, _ = select.select([sys.stdin], [], [], 0.05)
        if not ready:
            continue
        text = sys.stdin.readline().strip()
        if text in allowed:
            return int(text)
        print(prompt, flush=True)


def ask_screw_number(progress):
    return ask_number(progress, 5, "输入螺钉编号 1 到 5。")


def paired_tiles(payload, arm_name="左相机"):
    """Tiles that have both an upper and a lower hole in this frame."""
    if not payload.get("ok"):
        raise RuntimeError(f"{arm_name}没有给出瓦片：{payload.get('error') or payload}")
    groups = {}
    for item in payload.get("items") or []:
        if not item.get("ok") or item.get("name") not in ("upper", "lower"):
            continue
        groups.setdefault(item.get("tile"), {})[item["name"]] = item
    tiles = [pair for pair in groups.values() if "upper" in pair and "lower" in pair]
    if not tiles:
        raise RuntimeError(f"{arm_name}没有成对的瓦片")
    return tiles


def number_tiles(tiles):
    """Number tiles from top to bottom, then left to right."""
    ranked = []
    for tile in tiles:
        pixels = []
        for role in ("upper", "lower"):
            raw = tile[role].get("pixel_xy")
            if raw is None:
                continue
            point = np.asarray(raw, dtype=float)
            if point.shape == (2,) and np.isfinite(point).all():
                pixels.append(point)
        center = np.mean(pixels, axis=0) if pixels else None
        ranked.append((tile, center))
    rows = []
    for tile, center in sorted(ranked, key=lambda item: 1e9 if item[1] is None else float(item[1][1])):
        if center is None or not rows or abs(float(center[1]) - rows[-1][0]) > 50.:
            anchor = 1e9 if center is None else float(center[1])
            rows.append([anchor, []])
        rows[-1][1].append((tile, center))
    numbered = []
    choice = 1
    for _anchor, row in rows:
        for tile, center in sorted(row, key=lambda item: 1e9 if item[1] is None else float(item[1][0])):
            numbered.append((choice, tile, center))
            choice += 1
    return numbered


def host_result_image(raw):
    """Map a container result path onto the directory mounted on this PC."""
    if not raw:
        return None
    path = Path(str(raw))
    mounted = TILE_RESULT_DIR / path.name
    if mounted.is_file():
        return mounted
    if path.is_file():
        return path
    return None


def open_result_image(path, label):
    print(f"{label}：{path}", flush=True)
    try:
        import os
        import subprocess
        if os.environ.get("DISPLAY"):
            subprocess.Popen(["xdg-open", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        return


def show_result_image(payload):
    """Open the perception result image."""
    source = host_result_image(payload.get("result_image") or "")
    if source is None:
        print("左相机没有给出可打开的结果图。", flush=True)
        return
    open_result_image(source, "左相机结果图")
    right = host_result_image(payload.get("result_image_right") or "")
    if right is not None:
        open_result_image(right, "右目结果图")


def show_tile_image(payload, numbered, image_path=None, title="左相机瓦片结果图"):
    """Open the result image with the choice numbers drawn on it."""
    image_path = image_path or TILE_CHOICE_IMAGE
    source = host_result_image(payload.get("result_image") or "")
    if source is None:
        print(f"{title}没有给出可打开的结果图。", flush=True)
        return
    shown = source
    try:
        import cv2
        image = cv2.imread(str(source))
        if image is not None:
            for choice, _tile, center in numbered:
                if center is None:
                    continue
                u, v = int(round(float(center[0]))), int(round(float(center[1])))
                cv2.circle(image, (u, v), 28, (0, 255, 255), -1)
                cv2.putText(image, str(choice), (u - 12, v + 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 3, cv2.LINE_AA)
            if cv2.imwrite(str(image_path), image):
                shown = image_path
    except Exception as exc:
        print(f"结果图没能标上序号：{exc}", flush=True)
    open_result_image(shown, title)


def feed_along_hole(flange, hole_pose, distance_m=DRILL_SPIN_FEED_M):
    """Translate a flange along the hole axis. Positive distance goes into the tile."""
    shifted = np.array(flange, dtype=float, copy=True)
    axis = np.asarray(hole_pose, dtype=float)[:3, 2]
    norm = float(np.linalg.norm(axis))
    if not np.isfinite(norm) or norm < 1e-8:
        raise RuntimeError("孔轴无效")
    shifted[:3, 3] = shifted[:3, 3] + axis / norm * float(distance_m)
    return shifted


def flange_for_drill(facing_flange, hole_point, outside_m=DRILL_OUTSIDE_M):
    """Keep the facing rotation and stop the drill tip outside_m short of the hole."""
    flange = np.asarray(facing_flange, dtype=float)
    tip = np.asarray(DRILL_TIP_IN_FLANGE_M, dtype=float)
    direction = flange[:3, :3] @ tip
    norm = float(np.linalg.norm(direction))
    if norm < 1e-8:
        raise ValueError("电钻头方向无效")
    direction = direction / norm
    point = flange[:3, 3] + flange[:3, :3] @ tip
    hole = np.asarray(hole_point, dtype=float).reshape(3)
    if float((hole - point) @ direction) < 0.:
        direction = -direction
    tip_goal = hole - float(outside_m) * direction
    goal = np.array(flange, copy=True)
    goal[:3, 3] = tip_goal - flange[:3, :3] @ tip
    return goal


def flange_for_insert(hole_pose, screw_length_m=INSERT_SCREW_LENGTH_M):
    """Keep the notch screw_length_m outside the hole so the screw can enter.

    Flange +Z still points into the tile. The screw fills the gap.
    """
    hole = np.asarray(hole_pose, dtype=float)
    goal = flange_for_grasp(hole)
    axis = hole[:3, 2]
    norm = float(np.linalg.norm(axis))
    if not np.isfinite(norm) or norm < 1e-8:
        raise RuntimeError("孔轴无效")
    goal[:3, 3] = goal[:3, 3] - axis / norm * float(screw_length_m)
    return goal


def rotvec_matrix(rotvec):
    """Rotation matrix of a rotation vector in radians."""
    vec = np.asarray(rotvec, dtype=float).reshape(3)
    angle = float(np.linalg.norm(vec))
    if angle < 1e-12:
        return np.eye(3)
    axis = vec / angle
    x, y, z = axis
    cosine = float(np.cos(angle))
    sine = float(np.sin(angle))
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]], dtype=float)
    return cosine * np.eye(3) + sine * skew + (1.0 - cosine) * np.outer(axis, axis)


def clamp_screw_delta(xyz_m, rotvec_rad, step_deg=None):
    """Limit one visual-servo step. Lateral and axial travel are limited separately."""
    xyz = np.asarray(xyz_m, dtype=float).reshape(3).copy()
    rot = np.asarray(rotvec_rad, dtype=float).reshape(3).copy()
    scaled = False
    lateral = float(np.linalg.norm(xyz[:2]))
    if lateral > ALIGN_STEP_M:
        xyz[:2] *= ALIGN_STEP_M / lateral
        scaled = True
    axial = abs(float(xyz[2]))
    if axial > ALIGN_STEP_M:
        xyz[2] *= ALIGN_STEP_M / axial
        scaled = True
    angle = float(np.linalg.norm(rot))
    limit_deg = ALIGN_STEP_DEG if step_deg is None else float(step_deg)
    limit = float(np.deg2rad(limit_deg))
    if angle > limit:
        rot *= limit / angle
        scaled = True
    return xyz, rot, scaled


def flange_after_screw_delta(flange, flange_cam, screw_cam, xyz_m, rotvec_rad):
    """Move the flange by the rigid motion that the screw frame asks for.

    xyz_m and rotvec_rad are in the current screw frame. The screw stays fixed
    in the gripper, so the flange takes the same motion.
    """
    delta = np.eye(4)
    delta[:3, :3] = rotvec_matrix(rotvec_rad)
    delta[:3, 3] = np.asarray(xyz_m, dtype=float).reshape(3)
    mount = np.asarray(flange_cam, dtype=float) @ np.asarray(screw_cam, dtype=float)
    correction = mount @ delta @ np.linalg.inv(mount)
    return np.asarray(flange, dtype=float) @ correction


def scale_screw_delta_for_flange(flange, flange_cam, screw_cam, xyz_m, rotvec_rad,
                                 max_flange_m=None):
    """Shrink one screw-frame step so the flange translation stays small."""
    if max_flange_m is None:
        max_flange_m = ALIGN_FLANGE_STEP_M
    xyz = np.asarray(xyz_m, dtype=float).reshape(3).copy()
    rot = np.asarray(rotvec_rad, dtype=float).reshape(3).copy()
    goal = flange_after_screw_delta(flange, flange_cam, screw_cam, xyz, rot)
    travel = float(np.linalg.norm(goal[:3, 3] - np.asarray(flange, dtype=float)[:3, 3]))
    if travel <= float(max_flange_m) + 1e-9:
        return xyz, rot, goal, False
    scale = float(max_flange_m) / travel
    xyz *= scale
    rot *= scale
    goal = flange_after_screw_delta(flange, flange_cam, screw_cam, xyz, rot)
    return xyz, rot, goal, True


def screw_pose_from_align(payload):
    """Current screw frame in the left camera, from an align result."""
    frame = payload.get("screw_frame_cam") or {}
    return pose_from_xyz_quat(frame["origin_m"], frame["quat_xyzw"])


def align_trigger(hole, target_gap_mm=None, request_id=None):
    """One align trigger. target_gap_mm asks the camera for a forward step too."""
    body = {"mode": "align", "hole": hole}
    if target_gap_mm is not None:
        body["target_gap_mm"] = float(target_gap_mm)
    if request_id:
        body["request_id"] = str(request_id)
    return json.dumps(body, ensure_ascii=False, separators=(",", ":"))


def perception_reply_status(payload, modes, request_id=None):
    """ignore a stale or foreign result, republish on busy, otherwise accept it."""
    if not isinstance(payload, dict) or payload.get("mode") not in modes:
        return "ignore"
    if request_id is not None and str(payload.get("request_id") or "") != str(request_id):
        return "ignore"
    error = str(payload.get("error") or "")
    if error.startswith("busy"):
        return "busy"
    return "ready"


def align_command(payload, advance=False, seat_gap_mm=None, step_deg=None):
    """Decide the next near-hole step from one align result.

    advance is false while the axis and the lateral error are still large:
    the step then has no forward component. Once those are converged, advance
    may close the gap down to ALIGN_SEAT_GAP_MM, and never backs the screw out.
    Returns ("done"|"abort"|"retry"|"move", detail).
    """
    if payload.get("mode") != "align":
        return "abort", "结果不是 align"
    if not payload.get("ok") or not payload.get("stable", False):
        err = str(payload.get("error") or "align 失败")
        detail = str(payload.get("error_detail") or "")
        note = err if not detail else f"{err}（{detail}）"
        if err in ("帧间不稳", "未捕获") or err.startswith("unstable:"):
            return "retry", note
        return "abort", note
    try:
        err = payload["err_screw_frame"]
        lateral = float(err["lateral_mm"])
        angle = float(err["angle_deg"])
        gap = float(err["gap_mm"])
        delta = payload["delta_screw_frame"]
        xyz = np.asarray(
            delta["xyz_with_step_m" if advance else "xyz_m"], dtype=float).reshape(3)
        rot = np.asarray(delta["rotvec_rad"], dtype=float).reshape(3)
    except (KeyError, TypeError, ValueError):
        return "abort", "align 结果缺少误差或增量"
    if (not np.isfinite(lateral) or not np.isfinite(angle) or not np.isfinite(gap)
            or not np.isfinite(xyz).all() or not np.isfinite(rot).all()):
        return "abort", "align 误差不是有限数"
    if seat_gap_mm is None:
        seat_gap_mm = ALIGN_SEAT_GAP_MM
    seat_gap_mm = float(seat_gap_mm)
    if (lateral > ALIGN_ABORT_LATERAL_MM or angle > ALIGN_ABORT_ANGLE_DEG
            or gap > ALIGN_ABORT_GAP_MM or gap < -seat_gap_mm):
        return "abort", (
            f"偏差过大：横向 {lateral:.2f} mm，夹角 {angle:.2f}°，间隙 {gap:.2f} mm")
    seated = gap <= seat_gap_mm
    if payload.get("converged") and (not advance or seated):
        return "done", ""
    xyz = np.array(xyz, copy=True)
    if advance and payload.get("converged"):
        xyz[2] = min(max(float(xyz[2]), 0.0), ALIGN_STEP_M)
    else:
        xyz[2] = 0.0
    xyz, rot, scaled = clamp_screw_delta(xyz, rot, step_deg)
    travel = float(np.linalg.norm(xyz))
    turn = float(np.rad2deg(np.linalg.norm(rot)))
    if travel < 0.00015 and turn < 0.15:
        if payload.get("converged") and (not advance or seated):
            return "done", ""
        return "abort", "对准增量已经小于 0.15 mm，视觉仍未收敛"
    return "move", (xyz, rot, scaled, lateral, angle, gap)


def screw_is_held(progress, interface, label):
    """Feature 8: whether the gripper is holding a screw. The arm stays put."""
    payload = read_left_perception(
        progress, "grasp", ("grasp",),
        f"已触发左相机 grasp，在抬起位确认{label}是否抓住。",
        "play_left_grasp_check", interface=interface)
    show_result_image(payload)
    grasp = payload.get("grasp") or {}
    held = bool(payload.get("ok") and grasp.get("held"))
    score = grasp.get("score")
    score_text = f"{float(score):.2f}" if isinstance(score, (int, float)) else "无"
    print(f"{label}抬起后抓取确认：{'已抓住' if held else '没抓住'}，"
          f"置信度 {score_text}，{payload.get('error') or '无错误'}。", flush=True)
    return held


def return_and_regrasp(interface, kine, gripper, current, mask, allow_large, label,
                       grasp_goal, reverse_rows, forward_rows, close_opening,
                       carry_opening, lift_m, right_hold):
    """Open, go back to the grasp, close, replay the later points, and lift again."""

    def hold():
        interface.submit(current, mask)
        interface.feedback()

    print(f"{label}没抓住。夹爪松开，回到抓取位重新抓取，再走后面的点。", flush=True)
    settle_gripper(gripper, 4, 1000, hold)
    print(f"{label}从抬起位竖直下降 {lift_m * 1000:.0f} mm，回到最后一个调整点，"
          f"{GRASP_LIFT_VEL_MM_S:.0f} mm/s。", flush=True)
    if not run_vertical_line(
            interface, kine, np.rad2deg(current[:7]), -float(lift_m),
            f"{label}回到最后一个调整点",
            vel_mm_s=GRASP_LIFT_VEL_MM_S):
        raise RuntimeError(f"{label}回到调整点没有到位，停在抬起位")
    current = interface.feedback()
    for row in reverse_rows:
        current = move_left_joints(
            interface, current, row, allow_large, f"{label}退回调整点",
            gripper, 4, 1000, right_hold=right_hold)
        settle_gripper(gripper, 4, 1000, hold)
    current = move_left_joints(
        interface, current, grasp_goal, allow_large, f"{label}回到抓取位",
        gripper, 4, 1000, right_hold=right_hold)
    settle_gripper(gripper, 4, 1000, hold)
    pause_holding(SCREW4_GRASP_PAUSE_SEC, hold,
                  f"抓取位停 {SCREW4_GRASP_PAUSE_SEC:.0f} 秒。")
    settle_gripper(gripper, 4, close_opening, hold)
    for index, row in enumerate(forward_rows, 1):
        current = move_left_joints(
            interface, current, row, allow_large, f"{label}抓取后调整 {index}",
            gripper, 4, carry_opening, right_hold=right_hold)
        settle_gripper(gripper, 4, carry_opening, hold)
    print(f"{label}从最后一个调整点竖直上升 {lift_m * 1000:.0f} mm，"
          f"{GRASP_LIFT_VEL_MM_S:.0f} mm/s。", flush=True)
    if not run_vertical_line(
            interface, kine, np.rad2deg(current[:7]), float(lift_m),
            f"{label}重新抬起", vel_mm_s=GRASP_LIFT_VEL_MM_S):
        raise RuntimeError(f"{label}重新抬起没有到位，停在最后一个调整点")
    current = interface.feedback()
    settle_gripper(gripper, 4, carry_opening, hold)
    return current


def ensure_screw_held_at_lift(interface, kine, gripper, current, mask, allow_large, label,
                              grasp_goal, reverse_rows, forward_rows, close_opening,
                              carry_opening, lift_m, right_hold):
    """At the 40 mm lift, keep going only when the screw is held. Otherwise regrasp."""
    for attempt in range(1, GRASP_ATTEMPTS + 1):
        def hold():
            interface.submit(current, mask)
            interface.feedback()

        if screw_is_held(hold, interface, label):
            print(f"{label}已抓住，继续后面的点。", flush=True)
            return current
        if attempt == GRASP_ATTEMPTS:
            settle_gripper(gripper, 4, 1000, hold)
            raise RuntimeError(
                f"{label}抬起后连续 {GRASP_ATTEMPTS} 次没抓住，已松开，停在抬起位")
        current = return_and_regrasp(
            interface, kine, gripper, current, mask, allow_large, label,
            grasp_goal, reverse_rows, forward_rows, close_opening,
            carry_opening, lift_m, right_hold)
    return current


def servo_align_insert(interface, kine, gripper, current, mask, hole_key, hold_opening,
                       rotation=4, target_gap_mm=None, step_deg=None):
    """Feature 9: align the screw while it is still outside the insert point.

    Axis and lateral error are removed first. Depth then holds the requested
    tip gap and does not back the screw out. The caller inserts afterwards.
    """
    if target_gap_mm is None:
        target_gap_mm = ALIGN_SEAT_GAP_MM
    target_gap_mm = float(target_gap_mm)
    step_deg = ALIGN_STEP_DEG if step_deg is None else float(step_deg)
    flange_cam = load_left_eye()

    def keep_grip():
        gripper.set_absolute_rotation(int(rotation))
        gripper._grip_target = None
        gripper.set_opening(int(hold_opening))

    def hold():
        interface.submit(current, mask)
        interface.feedback()
        keep_grip()

    def run_phase(advance, label):
        nonlocal current
        moves = 0
        look = 0
        retries = 0
        while moves < ALIGN_MAX_STEPS:
            request_id = uuid.uuid4().hex
            trigger = align_trigger(
                hole_key, target_gap_mm if advance else None, request_id=request_id)
            payload = read_left_perception(
                hold, trigger, ("align",),
                f"已触发左相机 align，{label}。",
                "play_left_align", interface=interface,
                request_id=request_id, timeout_s=ALIGN_RESULT_TIMEOUT_S,
                republish_busy=True)
            show_result_image(payload)
            action, detail = align_command(payload, advance, target_gap_mm, step_deg)
            if action == "retry":
                retries += 1
                print(f"{label}{detail}，重新触发视觉。", flush=True)
                if retries >= ALIGN_UNSTABLE_RETRIES:
                    raise AlignAbort(
                        f"{label}停下：连续 {ALIGN_UNSTABLE_RETRIES} 次{detail}")
                continue
            retries = 0
            look += 1
            err = payload.get("err_screw_frame") or {}
            if err:
                print(
                    f"{label}第 {look} 次：横向 {float(err.get('lateral_mm', 0)):.2f} mm，"
                    f"夹角 {float(err.get('angle_deg', 0)):.2f}°，"
                    f"间隙 {float(err.get('gap_mm', 0)):.2f} mm，"
                    f"ex {float(err.get('ex_mm', 0)):.2f} mm，"
                    f"ey {float(err.get('ey_mm', 0)):.2f} mm。",
                    flush=True)
            if action != "move" and action != "done":
                raise AlignAbort(f"{label}停下：{detail}")
            if action == "done":
                print(f"{label}已对齐。", flush=True)
                return
            xyz, rot, scaled, _lateral, _angle, _gap = detail
            if scaled:
                print(f"单步超过 {ALIGN_STEP_M * 1000:.0f} mm 或 {step_deg:.0f}°，这一步已收小。",
                      flush=True)
            flange = flange_from_joints(kine, np.rad2deg(current[:7]))
            screw_cam = screw_pose_from_align(payload)
            xyz, rot, goal, flange_scaled = scale_screw_delta_for_flange(
                flange, flange_cam, screw_cam, xyz, rot)
            if flange_scaled:
                print(f"法兰平移超过 {ALIGN_FLANGE_STEP_M * 1000:.0f} mm，这一步已收小。",
                      flush=True)
            reference = np.rad2deg(current[:7])
            solved = solve_left_flange(kine, goal, reference)
            if solved is None:
                raise AlignAbort(f"{label}微调逆解失败，停在当前孔外位置")
            print(
                f"沿当前螺丝系平移 {float(np.linalg.norm(xyz)) * 1000:.2f} mm，"
                f"转动 {float(np.rad2deg(np.linalg.norm(rot))):.2f}°，"
                f"法兰平移 {float(np.linalg.norm(goal[:3, 3] - flange[:3, 3])) * 1000:.2f} mm，"
                f"{ALIGN_VEL_MM_S:.0f} mm/s。",
                flush=True)
            if not run_flange_line(
                    interface, kine, reference, goal,
                    f"{label}微调", keep_grip,
                    vel_mm_s=ALIGN_VEL_MM_S, acc_mm_s2=ALIGN_ACC_MM_S2):
                raise AlignAbort(f"{label}微调没有到位，停在孔外")
            current = interface.feedback()
            settle_gripper(gripper, rotation, hold_opening, hold)
            moves += 1
        raise AlignAbort(f"{label}在 {ALIGN_MAX_STEPS} 次内没有对齐，停在孔外")

    print("孔外视觉对准：先对齐螺丝轴和左右，再把螺丝尖间隙收到 "
          f"{target_gap_mm:.0f} mm。对准结束后才向里塞入。", flush=True)
    run_phase(False, "轴线和左右")
    run_phase(True, "深度")
    return current


def solve_insert(kine, hole_pose, reference_deg, progress=None):
    """Stop the notch 31 mm outside the hole with the gripper horizontal.

    Flange +Z stays on the hole axis. The roll puts flange +Y on the red arrow.
    """
    if progress is not None:
        progress()
    grasp = flange_for_insert(spin_about_screw(hole_pose, INSERT_ROLL_DEG))
    joints = solve_left_flange(kine, grasp, reference_deg)
    if joints is None:
        return None
    return joints, float(INSERT_ROLL_DEG)


def move_left_joints(interface, current, goal_deg, allow_large, label, gripper=None, rotation=None, opening=None, right_hold=False, right_goal=None):
    """Joint interpolation of the left arm. The right arm keeps its current target.

    right_goal moves the right arm to those joints in the same interval.
    When a gripper target is given, that command is sent on every cycle so the
    fingers can turn while the arm moves.
    """
    goal = np.asarray(goal_deg, dtype=float).reshape(7)
    start = np.rad2deg(current[:7])
    delta = float(np.max(np.abs(goal - start)))
    if delta > 40. and not allow_large:
        raise RuntimeError(f"{label}单段 {delta:.1f}°。确认路径安全后加 --allow-large-move --execute。")
    target = current.copy()
    target[:7] = np.deg2rad(goal)
    duration = segment_seconds(start, goal)
    if right_goal is not None:
        right_goal = np.asarray(right_goal, dtype=float).reshape(7)
        right_start = np.rad2deg(current[7:])
        right_delta = float(np.max(np.abs(right_goal - right_start)))
        if right_delta > 40. and not allow_large:
            raise RuntimeError(f"{label}右臂单段 {right_delta:.1f}°。确认路径安全后加 --allow-large-move --execute。")
        target[7:] = np.deg2rad(right_goal)
        duration = max(duration, segment_seconds(right_start, right_goal))
        left_mask = np.array([True] * 14)
        held = "右臂同时到位。"
    else:
        left_mask = np.array([True] * 7 + ([True] * 7 if right_hold else [False] * 7))
        held = "右臂停住。" if right_hold else "右臂不动。"
    print(f"{label}，约 {duration:.1f} s，{held}", flush=True)
    begin = time.monotonic()
    settled = None
    period = 1. / 50.
    while True:
        now = time.monotonic()
        fraction = (now - begin) / duration
        command = (1. - blend(fraction)) * current + blend(fraction) * target
        interface.submit(command, left_mask)
        if gripper is not None:
            gripper.set_absolute_rotation(int(rotation))
            gripper._grip_target = None
            gripper.set_opening(int(opening))
        feedback = interface.feedback()
        error = float(np.max(np.abs(feedback[left_mask] - target[left_mask])))
        if now - begin >= duration and error <= np.deg2rad(0.5):
            settled = now if settled is None else settled
            if now - settled >= 0.5:
                return feedback
        else:
            settled = None
        if now - begin > duration + 30.:
            raise RuntimeError(f"{label}没有到位")
        time.sleep(max(0., period - (time.monotonic() - now)))


def settle_gripper(gripper, rotation, opening, hold):
    print(f"左夹爪转到 {rotation}°，开合到 {opening}。未到位就继续下发，不报错。", flush=True)
    announced = time.monotonic()
    while True:
        gripper.set_absolute_rotation(int(rotation))
        gripper._grip_target = None
        gripper.set_opening(int(opening))
        hold()
        status = gripper.status()
        if (abs(status["rotation_deg"] - rotation) <= GRIP_ROTATION_TOL_DEG
                and abs(status["position"] - opening) <= GRIP_OPENING_TOL):
            print(f"夹爪到位：旋转 {status['rotation_deg']}°，开合 {status['position']}。", flush=True)
            return
        if time.monotonic() - announced >= 1.:
            print(f"夹爪继续前往 {int(rotation)}° / {int(opening)}："
                  f"旋转 {status['rotation_deg']}°，开合 {status['position']}。", flush=True)
            announced = time.monotonic()
        time.sleep(0.02)


def pause_holding(seconds, hold, text):
    print(text, flush=True)
    deadline = time.monotonic() + float(seconds)
    while time.monotonic() < deadline:
        hold()
        time.sleep(0.02)


def insert_held_screw(interface, kine, gripper, current, mask, hole_pose, allow_large, hole_name,
                      right_hold=False, green_m=None, red_m=0.0, pitch_deg=None, straight=False,
                      hold_opening=None, align_hole="upper", post_green_m=0.0, post_red_m=0.0):
    """Seat the screw outside the hole, align it visually, then push, spin, and open."""
    if green_m is None:
        green_m = INSERT_GREEN_M
    if pitch_deg is None:
        pitch_deg = INSERT_RED_PITCH_DEG
    if hold_opening is None:
        hold_opening = SCREW4_POST_GRASP_OPENING
    hole_pose = shift_along_green(hole_pose, green_m)
    hole_pose = shift_along_red(hole_pose, red_m)
    hole_pose = pitch_against_green(hole_pose, pitch_deg)
    notes = []
    if abs(green_m) >= 5e-5:
        green_word = "反方向" if green_m < 0 else "正方向"
        notes.append(f"沿绿箭头{green_word} {abs(green_m) * 1000:.0f} mm")
    if abs(red_m) >= 5e-5:
        red_word = "反方向" if red_m < 0 else "正方向"
        notes.append(f"沿红箭头{red_word} {abs(red_m) * 1000:.0f} mm")
    if abs(pitch_deg) >= 1e-6:
        pitch_word = "下降" if pitch_deg < 0 else "抬起"
        notes.append(f"绕红箭头{pitch_word} {abs(pitch_deg):g}°")
    detail = "，".join(notes)
    print(f"{hole_name}塞入目标{detail}：{xyzabc_text(kine, hole_pose)}", flush=True)

    def hold():
        interface.submit(current, mask)
        interface.feedback()

    solved = solve_insert(kine, hole_pose, np.rad2deg(current[:7]), hold)
    if solved is None:
        raise RuntimeError(f"{hole_name}塞入逆解失败，停在正对位置")
    _insert_joints, roll = solved
    spun = spin_about_screw(hole_pose, roll)
    outside_m = INSERT_SCREW_LENGTH_M + ALIGN_BEFORE_INSERT_M
    outside_pose = flange_for_insert(spun, outside_m)
    outside_joints = solve_left_flange(kine, outside_pose, np.rad2deg(current[:7]))
    if outside_joints is None:
        raise RuntimeError(
            f"{hole_name}孔外 {outside_m * 1000:.0f} mm 的逆解失败，停在正对位置")
    print(f"夹爪末端先停在孔外 {outside_m * 1000:.0f} mm，"
          f"这是塞入点沿孔轴向外 {ALIGN_BEFORE_INSERT_M * 1000:.0f} mm。"
          f"在这里对准，然后再向里塞入。"
          f"法兰 +Z 沿孔轴，绕孔轴 {roll:.0f}°，法兰 +Y 沿红箭头，夹爪水平。",
          flush=True)
    outside_label = f"左臂到{hole_name}对准位，孔外 {outside_m * 1000:.0f} mm"
    if straight:
        print(f"{outside_label}，从正对位置沿直线过去，{LINE_VEL_MM_S:.0f} mm/s。", flush=True)
        if not run_keep_line(
                interface, kine, np.rad2deg(current[:7]), outside_joints, outside_label):
            raise RuntimeError(f"{hole_name}孔外对准位置没有到位，停在正对位置")
        current = interface.feedback()
    else:
        current = move_left_joints(
            interface, current, outside_joints, allow_large, outside_label,
            right_hold=right_hold)
    pause_holding(TILE_INSERT_PAUSE_SEC, hold,
                  f"孔外 {outside_m * 1000:.0f} mm 停 {TILE_INSERT_PAUSE_SEC:.0f} 秒后对准。")
    current = servo_align_insert(
        interface, kine, gripper, current, mask, align_hole, hold_opening,
        target_gap_mm=ALIGN_BEFORE_INSERT_M * 1000.0,
        step_deg=LOWER_ALIGN_STEP_DEG if align_hole == "lower" else ALIGN_STEP_DEG)
    aligned = flange_from_joints(kine, np.rad2deg(current[:7]))

    def keep_closed():
        gripper.set_absolute_rotation(4)
        gripper._grip_target = None
        gripper.set_opening(int(hold_opening))

    post_green_m = float(post_green_m)
    post_red_m = float(post_red_m)
    if abs(post_green_m) >= 5e-5 or abs(post_red_m) >= 5e-5:
        shifted = shift_flange_along_hole_green(aligned, hole_pose, post_green_m)
        shifted = shift_flange_along_hole_red(shifted, hole_pose, post_red_m)
        if solve_left_flange(kine, shifted, np.rad2deg(current[:7])) is None:
            raise RuntimeError("对准后的红绿偏移逆解失败，停在孔外对准位置")
        green_word = "反方向" if post_green_m < 0 else "正方向"
        red_word = "反方向" if post_red_m < 0 else "正方向"
        print(f"对准后的塞入位置沿绿箭头{green_word} {abs(post_green_m) * 1000:.1f} mm、"
              f"红箭头{red_word} {abs(post_red_m) * 1000:.1f} mm。", flush=True)
        if not run_flange_line(
                interface, kine, np.rad2deg(current[:7]), shifted,
                "对准后沿红绿箭头移到塞入位置", keep_closed, vel_mm_s=LINE_VEL_MM_S):
            raise RuntimeError(f"{hole_name}对准后的红绿偏移没有到位，停在孔外对准位置")
        current = interface.feedback()
        aligned = flange_from_joints(kine, np.rad2deg(current[:7]))
    after_align_m = (
        LOWER_INSERT_AFTER_ALIGN_M if align_hole == "lower" else INSERT_AFTER_ALIGN_M)
    spin_feed_m = (
        LOWER_INSERT_SPIN_FEED_M if align_hole == "lower" else INSERT_SPIN_FEED_M)
    at_insert = feed_along_hole(aligned, aligned, after_align_m)
    if solve_left_flange(kine, at_insert, np.rad2deg(current[:7])) is None:
        raise RuntimeError(
            f"从对准位置向里 {after_align_m * 1000:.0f} mm 的逆解失败，停在孔外")
    print(f"对准后沿螺丝轴向里 {after_align_m * 1000:.0f} mm，到达塞入点。", flush=True)

    if not run_flange_line(
            interface, kine, np.rad2deg(current[:7]), at_insert,
            f"沿螺丝轴向里 {after_align_m * 1000:.0f} mm", keep_closed,
            vel_mm_s=LINE_VEL_MM_S):
        raise RuntimeError(f"{hole_name}进入塞入点没有到位，停在孔外对准位置")
    current = interface.feedback()
    seated = flange_from_joints(kine, np.rad2deg(current[:7]))
    closer = feed_along_hole(seated, seated, spin_feed_m)
    if solve_left_flange(kine, closer, np.rad2deg(current[:7])) is None:
        raise RuntimeError(
            f"沿螺丝轴推进 {spin_feed_m * 1000:g} mm 的逆解失败，停在塞入点")
    spin_speed = half_rotate_speed(gripper.rotate_speed)
    print(f"对准后沿螺丝轴直线推进 {spin_feed_m * 1000:g} mm，"
          f"同时夹爪转到 {TILE_SPIN_DEG}°，用时 {SPIN_FEED_SEC:g} 秒。"
          f"这次旋转速度是 {spin_speed}，平时是 {gripper.rotate_speed}。", flush=True)
    saved_speed = gripper.rotate_speed
    gripper.set_rotate_speed(spin_speed)
    try:
        def turn_while_closing():
            gripper.set_absolute_rotation(int(TILE_SPIN_DEG))
            gripper._grip_target = None
            gripper.set_opening(int(hold_opening))

        if not run_flange_line(
                interface, kine, np.rad2deg(current[:7]), closer,
                f"沿螺丝轴推进 {spin_feed_m * 1000:g} mm", turn_while_closing,
                vel_mm_s=spin_feed_m * 1000. / SPIN_FEED_SEC):
            raise RuntimeError("沿螺丝轴推进没有到位，停在塞入点")
        current = interface.feedback()
        settle_gripper(gripper, TILE_SPIN_DEG, hold_opening, hold)
    finally:
        gripper.set_rotate_speed(saved_speed)
    settle_gripper(gripper, TILE_SPIN_DEG, 1000, hold)
    pause_holding(TILE_OPEN_PAUSE_SEC, hold, f"松开后停 {TILE_OPEN_PAUSE_SEC:.0f} 秒。")
    return current


def screw4_grasp_pose(kine, hole_pose):
    """Taught screw-4 grasp, then any lift / green / red-arrow shifts still configured."""
    taught = flange_from_joints(kine, SCREW4_DEG[1])
    lifted = hover_above(taught, SCREW4_GRASP_LIFT_M)
    greened = shift_flange_along_hole_green(lifted, hole_pose, SCREW4_GRASP_GREEN_M)
    return shift_flange_along_hole_red(greened, hole_pose, SCREW4_GRASP_RED_M)


def screw4_vertical_joints(kine):
    """Return the last post-grasp adjustment and its 40 mm vertical lift."""
    pre_lift_joints = np.asarray(SCREW4_DEG[SCREW4_LIFT_INDEX - 1], dtype=float)
    pre_lift = flange_from_joints(kine, pre_lift_joints)
    lifted = hover_above(pre_lift, SCREW4_POST_GRASP_LIFT_M)
    lift_joints = solve_left_flange(kine, lifted, pre_lift_joints)
    if lift_joints is None:
        raise RuntimeError(
            f"第 4 号螺钉抓取后调整位竖直上升 "
            f"{SCREW4_POST_GRASP_LIFT_M * 1000:.0f} mm 的逆解失败")
    return pre_lift_joints, lift_joints


def play_side_left(interface, kine, gripper, current, mask, allow_large, hole_pose):
    """Taught left-arm path for screw 4. The right arm is not commanded."""
    labels = [
        "第 4 号螺钉接近位",
        "第 4 号螺钉抓取位",
        "第 4 号螺钉抓取后调整 1",
        "第 4 号螺钉抓取后调整 2",
        "第 4 号螺钉抓取后调整 3",
        "第 4 号螺钉抓取后调整 4",
        "第 4 号螺钉抬升",
        "第 4 号螺钉抬升",
        "第 4 号螺钉抬升",
        "第 4 号螺钉抬升",
        "瓦片观察位",
        "上螺丝孔正对位置",
    ]
    if not (len(labels) == len(SCREW4_DEG) == len(SCREW4_GRIP)):
        raise RuntimeError("第 4 号螺钉示教点数不一致")
    upper_hole = None
    grasp_goal = None
    for index, (row, grip, label) in enumerate(zip(SCREW4_DEG, SCREW4_GRIP, labels)):
        goal = row
        move_label = f"左臂到{label}"
        if index == 1:
            lifted = screw4_grasp_pose(kine, hole_pose)
            solved_lift = solve_left_flange(kine, lifted, row)
            if solved_lift is None:
                raise RuntimeError("第 4 号螺钉抓取位的逆解失败，停在接近位")
            goal = solved_lift
            notes = []
            if abs(SCREW4_GRASP_LIFT_M) >= 5e-5:
                vertical_word = "向上" if SCREW4_GRASP_LIFT_M > 0 else "向下"
                notes.append(
                    f"竖直{vertical_word} {abs(SCREW4_GRASP_LIFT_M) * 1000:.1f} mm")
            if abs(SCREW4_GRASP_GREEN_M) >= 5e-5:
                green_word = "反方向" if SCREW4_GRASP_GREEN_M < 0 else "正方向"
                notes.append(f"沿绿箭头{green_word} {abs(SCREW4_GRASP_GREEN_M) * 1000:.1f} mm")
            if abs(SCREW4_GRASP_RED_M) >= 5e-5:
                red_word = "反方向" if SCREW4_GRASP_RED_M < 0 else "正方向"
                notes.append(f"沿红箭头{red_word} {abs(SCREW4_GRASP_RED_M) * 1000:.1f} mm")
            detail = ("，" + "，".join(notes)) if notes else ""
            move_label = f"左臂到第 4 号螺钉抓取位{detail}"
            grasp_goal = np.asarray(goal, dtype=float)
        elif index == len(SCREW4_DEG) - 1:
            if upper_hole is None:
                raise RuntimeError("没有选中瓦片上孔，停在瓦片观察位")
            facing = flange_from_joints(kine, row)
            shifted = shift_flange_along_hole_green(facing, upper_hole, UPPER_FACE_GREEN_M)
            solved_face = solve_left_flange(kine, shifted, row)
            if solved_face is None:
                raise RuntimeError(
                    f"上螺丝孔正对位置沿绿箭头反方向 {abs(UPPER_FACE_GREEN_M) * 1000:.0f} mm "
                    "的逆解失败，停在瓦片观察位")
            goal = solved_face
            move_label = (
                f"左臂到上螺丝孔正对位置，沿绿箭头反方向 {abs(UPPER_FACE_GREEN_M) * 1000:.0f} mm，"
                "五次多项式插值，两端速度和加速度为零")
        if len(SCREW4_DEG) - 3 <= index < len(SCREW4_DEG) - 1:
            move_label += "。从正对前 2 个点起用五次多项式插值到正对位置，两端速度和加速度为零"
        if index == SCREW4_LIFT_INDEX:
            move_label = (
                f"左臂从第 4 号螺钉抓取后调整 4 竖直上升 "
                f"{SCREW4_POST_GRASP_LIFT_M * 1000:.0f} mm")
            print(
                f"{move_label}，姿态保持调整 4，{GRASP_LIFT_VEL_MM_S:.0f} mm/s。",
                flush=True)
            if not run_vertical_line(
                    interface, kine, np.rad2deg(current[:7]), SCREW4_POST_GRASP_LIFT_M,
                    move_label, vel_mm_s=GRASP_LIFT_VEL_MM_S):
                raise RuntimeError(f"{move_label}没有到位，停在抓取位")
            current = interface.feedback()
        else:
            current = move_left_joints(
                interface, current, goal, allow_large, move_label)

        def hold():
            interface.submit(current, mask)
            interface.feedback()

        rotation, opening = grip
        settle_gripper(gripper, rotation, opening, hold)
        if index == 1:
            pause_holding(SCREW4_GRASP_PAUSE_SEC, hold,
                          f"抓取位停 {SCREW4_GRASP_PAUSE_SEC:.0f} 秒。")
            settle_gripper(gripper, rotation, SCREW4_CLOSE_OPENING, hold)
        if index == SCREW4_LIFT_INDEX:
            if grasp_goal is None:
                raise RuntimeError("没有第 4 号螺钉抓取位，停在抬起位")
            current = ensure_screw_held_at_lift(
                interface, kine, gripper, current, mask, allow_large, "第 4 号螺钉",
                grasp_goal, SCREW4_DEG[2:SCREW4_LIFT_INDEX - 1][::-1],
                SCREW4_DEG[2:SCREW4_LIFT_INDEX], SCREW4_CLOSE_OPENING,
                SCREW4_POST_GRASP_OPENING, SCREW4_POST_GRASP_LIFT_M, False)
        if index != TILE_LOOK_INDEX:
            continue
        while True:
            payload = read_left_perception(
                hold, "tile_pair", ("tile_pair",),
                "已触发左相机 tile_pair，等待瓦片上下孔。", "play_left_tiles",
                interface=interface)
            numbered = number_tiles(paired_tiles(payload))
            show_tile_image(payload, numbered)
            for choice, tile, _center in numbered:
                camera = pose_from_xyz_quat(tile["upper"]["xyz_m"], tile["upper"]["quat_xyzw"])
                print(f"瓦片 {choice} 上孔相机系 mm "
                      f"{np.round(camera[:3, 3] * 1000., 1).tolist()}", flush=True)
            prompt = f"输入瓦片编号 1 到 {len(numbered)}，输入 0 重新识别。"
            choice = ask_number(hold, len(numbered), prompt, allow_zero=True)
            if choice == 0:
                print("重新识别瓦片螺丝孔。", flush=True)
                continue
            break
        _choice, tile, _center = numbered[choice - 1]
        camera = pose_from_xyz_quat(tile["upper"]["xyz_m"], tile["upper"]["quat_xyzw"])
        flange = flange_from_joints(kine, np.rad2deg(current[:7]))
        upper_hole = screw_in_base(flange, load_left_eye(), camera)
        upper_hole = shift_along_green(upper_hole, UPPER_HOLE_GREEN_M)
        upper_hole = shift_along_red(upper_hole, UPPER_HOLE_RED_M)
        print(f"瓦片 {choice} 上孔左臂基座 XYZABC（毫米、度）{xyzabc_text(kine, upper_hole)}，"
              f"识别结果沿绿箭头正方向 {UPPER_HOLE_GREEN_M * 1000:g} mm、"
              f"红箭头反方向 {abs(UPPER_HOLE_RED_M) * 1000:g} mm。",
              flush=True)
    if upper_hole is None:
        raise RuntimeError("没有选中瓦片上孔，停在上螺丝孔正对位置")
    current = insert_held_screw(
        interface, kine, gripper, current, mask, upper_hole, allow_large, "上螺丝孔",
        post_green_m=POST_ALIGN_GREEN_M, post_red_m=POST_ALIGN_RED_M)
    current = move_left_joints(
        interface, current, TILE_RETREAT_DEG, allow_large,
        "左臂拧完上螺丝，夹爪打开后回到上螺丝孔正对位置")
    settle_gripper(gripper, TILE_SPIN_DEG, 1000, lambda: (
        interface.submit(current, mask), interface.feedback()))
    return interface.feedback()


def grasp_selected_screw(interface, kine, gripper, current, mask, allow_large):
    """Approach 60 mm above the hole, descend 25 mm onto the screw, then lift 30 mm."""
    flange_cam = load_left_eye()

    def hold():
        interface.submit(current, mask)
        interface.feedback()

    payload = read_left_workbench(hold, interface)
    show_result_image(payload)
    flange = flange_from_joints(kine, np.rad2deg(interface.feedback()[:7]))
    numbered = []
    for number, name, item in ordered_screws(payload):
        camera_pose = pose_from_xyz_quat(item["xyz_m"], item["quat_xyzw"])
        base_pose = screw_in_base(flange, flange_cam, camera_pose)
        note = ""
        if number == LEFT_INDEX:
            base_pose = shift_along_green(base_pose, LEFT_GREEN_M)
            base_pose = spin_about_screw(base_pose, LEFT_Z_CCW_DEG)
            note = (f"，沿工作台 -Y 加 {abs(LEFT_GREEN_M) * 1000:.0f} mm，"
                    f"绕 +Z 逆时针 {LEFT_Z_CCW_DEG:.0f}°")
        elif number == SIDE_LEFT_INDEX:
            base_pose = shift_along_green(base_pose)
            note = "，沿工作台 -Y 加 3 mm"
        numbered.append((number, name, base_pose))
        print(f"  {number} {name} 孔：基座 XYZABC（毫米、度）{xyzabc_text(kine, base_pose)}{note}", flush=True)
    choice = ask_screw_number(hold)
    if choice == SIDE_LEFT_INDEX:
        print(f"第 4 号螺钉走示教关节，右臂不动。"
              f"停 1 秒后开合收到 {SCREW4_CLOSE_OPENING}，再走 4 个调整点并保持 "
              f"4° / {SCREW4_POST_GRASP_OPENING}，随后竖直上升 "
              f"{SCREW4_POST_GRASP_LIFT_M * 1000:.0f} mm，"
              f"{GRASP_LIFT_VEL_MM_S:.0f} mm/s，在抬起位确认抓住后再继续。",
              flush=True)
        return play_side_left(interface, kine, gripper, current, mask, allow_large,
                              numbered[choice - 1][2])
    _number, name, screw = numbered[choice - 1]
    current = move_left_joints(
        interface, current, SCREW_READY_DEG, allow_large,
        "左臂到抓取准备位，夹爪保持 4° / 1000")
    reference = np.rad2deg(current[:7])
    descend = LEFT_DESCEND_M if choice == LEFT_INDEX else DESCEND_M
    solved = solve_vertical_grasp(kine, screw, reference, hold, descend)
    if solved is None:
        raise RuntimeError(f"{choice} 号螺钉 {name} 在缺口正对螺帽时左臂到不了，停在抓取准备位")
    _contact, approach, _lifted, approach_joints, _contact_joints, _lift_joints, roll = solved
    print(f"抓取 {choice} 号孔 {name} 上的螺钉。孔上方 {(APPROACH_ABOVE_M - descend) * 1000:.0f} mm 是螺帽。"
          f"缺口沿法兰 +Z 正对螺帽，绕螺钉轴 {roll}° 以便够到。"
          f"先到孔正上方 {APPROACH_ABOVE_M * 1000:.0f} mm，"
          f"再沿左臂基座竖直下降 {descend * 1000:.0f} mm，抓住后竖直上升 {LIFT_M * 1000:.0f} mm。"
          "下降和上升保持当时的法兰姿态。", flush=True)
    current = move_left_joints(
        interface, current, approach_joints, allow_large,
        f"左臂到 {choice} 号孔正上方 {APPROACH_ABOVE_M * 1000:.0f} mm")
    if not run_vertical_line(
            interface, kine, np.rad2deg(current[:7]), -descend,
            f"竖直下降 {descend * 1000:.0f} mm"):
        raise RuntimeError(f"{choice} 号螺钉竖直下降没有到位")
    current = interface.feedback()

    def hold_grasp():
        interface.submit(current, mask)
        interface.feedback()

    settle_gripper(gripper, 4, SCREW_HOLD_OPENING, hold_grasp)
    if not run_vertical_line(
            interface, kine, np.rad2deg(current[:7]), LIFT_M,
            f"抓取后竖直上升 {LIFT_M * 1000:.0f} mm"):
        raise RuntimeError(f"{choice} 号螺钉竖直上升没有到位")
    return interface.feedback()


def point4_against_red_joints(kine):
    """Taught point 4, shifted 2 mm against the result image's red arrow."""
    taught = flange_from_joints(kine, LEFT_SOLO_DEG[POINT4_INDEX - 1])
    shifted = np.array(taught, dtype=float, copy=True)
    shifted[:3, 3] = shifted[:3, 3] - LEFT_RED_IN_BASE * POINT4_AGAINST_RED_M
    joints = solve_left_flange(kine, shifted, LEFT_SOLO_DEG[POINT4_INDEX - 1])
    if joints is None:
        raise RuntimeError(f"第 4 点沿红箭头反方向 {POINT4_AGAINST_RED_M * 1000:.0f} mm 的逆解失败")
    return joints


def point5_dropped_joints(kine):
    """Taught point 5, shifted straight down in the left-arm base."""
    taught = flange_from_joints(kine, LEFT_SOLO_DEG[LINE_TO_INDEX - 1])
    dropped = hover_above(taught, -POINT5_DROP_M)
    joints = solve_left_flange(kine, dropped, LEFT_SOLO_DEG[LINE_TO_INDEX - 1])
    if joints is None:
        raise RuntimeError(f"第 5 点竖直下降 {POINT5_DROP_M * 1000:.0f} mm 的逆解失败")
    return joints


def pose_xyzabc(kine, pose_m):
    """SDK XYZABC in millimetres and degrees. pose_m is metres."""
    mat = np.array(pose_m, dtype=float, copy=True)
    mat[:3, 3] *= 1000.0
    pose = kine.mat4x4_to_xyzabc(mat.tolist())
    if not pose or len(pose) != 6 or not np.isfinite(pose).all():
        raise RuntimeError("法兰位姿不能转成 XYZABC")
    return [float(value) for value in pose]


def plan_keep_line(kine, start_deg, end_deg, label="第 4 点到第 5 点", vel_mm_s=None, acc_mm_s2=None):
    """Straight flange line that starts and ends on the taught joints."""
    start = [float(value) for value in np.asarray(start_deg, dtype=float).reshape(7)]
    goal = [float(value) for value in np.asarray(end_deg, dtype=float).reshape(7)]
    vel = LINE_VEL_MM_S if vel_mm_s is None else float(vel_mm_s)
    acc = LINE_ACC_MM_S2 if acc_mm_s2 is None else float(acc_mm_s2)
    points, point_set = kine.movL_KeepJA(start, goal, vel, acc, 50)
    if point_set is None or not points:
        raise RuntimeError(f"{label}直线规划失败")
    return points, point_set


def plan_vertical_line(kine, start_deg, distance_m, label="竖直移动", vel_mm_s=None, acc_mm_s2=None):
    """Move the live flange straight up or down. Its orientation stays put.

    Positive distance_m is up in the left-arm base. movLA is given the two
    Cartesian poses, so the path is that translation. movL_KeepJA instead
    joins two joint solutions, and any orientation difference swings the fingers.
    """
    start = [float(value) for value in np.asarray(start_deg, dtype=float).reshape(7)]
    start_pose = flange_from_joints(kine, start)
    end_pose = hover_above(start_pose, distance_m)
    vel = LINE_VEL_MM_S if vel_mm_s is None else float(vel_mm_s)
    acc = LINE_ACC_MM_S2 if acc_mm_s2 is None else float(acc_mm_s2)
    points, point_set = kine.movLA(
        pose_xyzabc(kine, start_pose), pose_xyzabc(kine, end_pose), start, vel, acc, 50)
    if point_set is None or not points:
        raise RuntimeError(f"{label}直线规划失败")
    return points, point_set


def plan_flange_line(kine, start_deg, end_pose, label="微调", vel_mm_s=None, acc_mm_s2=None):
    """Straight flange line from the live joints to a nearby flange pose."""
    start = [float(value) for value in np.asarray(start_deg, dtype=float).reshape(7)]
    start_pose = flange_from_joints(kine, start)
    vel = ALIGN_VEL_MM_S if vel_mm_s is None else float(vel_mm_s)
    acc = ALIGN_ACC_MM_S2 if acc_mm_s2 is None else float(acc_mm_s2)
    points, point_set = kine.movLA(
        pose_xyzabc(kine, start_pose), pose_xyzabc(kine, end_pose), start, vel, acc, 50)
    if point_set is None or not points:
        raise RuntimeError(f"{label}直线规划失败")
    return points, point_set


def run_planned_line(interface, kine, plan, during=None):
    """Run one left-arm Cartesian point set. The right arm is not in the plan."""

    def action(robot, _dcss):
        if not getattr(interface, "planner_ready", False):
            cfg = default_sdk_root() / "CommonConfig/M6S-Lite-CCS-615-AB-NN.MvKDCfg"
            if not robot.pln_init(str(cfg)):
                raise RuntimeError(f"规划限位初始化失败：{cfg}")
            interface.planner_ready = True
        points, point_set = plan()
        goal = [float(value) for value in points[-1]]
        try:
            robot.setPln_Cart("A", point_set)
            deadline = time.monotonic() + 15.
            started = time.monotonic()
            saw = False
            while time.monotonic() < deadline:
                if during is not None:
                    during()
                data, _feedback = interface._read(starting=True)
                output = data["outputs"][0]
                code = traj_code(output["traj_state"])
                gap = max(abs(left - right) for left, right in zip(output["fb_joint_pos"], goal))
                if code != 0:
                    saw = True
                if code == 0 and gap < 0.5 and (saw or time.monotonic() - started > 0.4):
                    return True
                time.sleep(0.05)
            robot.stopRunPln_joint("A")
            return False
        finally:
            kine.destroy_point_set(point_set)

    return interface.exclusive(action)


def run_keep_line(interface, kine, start_deg, end_deg, label="第 4 点到第 5 点", during=None,
                  vel_mm_s=None, acc_mm_s2=None):
    """Flange line between two joint poses. during() can overlap a gripper command."""
    goal = [float(value) for value in np.asarray(end_deg, dtype=float).reshape(7)]

    def plan():
        return plan_keep_line(kine, start_deg, goal, label, vel_mm_s, acc_mm_s2)

    return run_planned_line(interface, kine, plan, during)


def run_vertical_line(interface, kine, start_deg, distance_m, label="竖直移动", during=None,
                      vel_mm_s=None, acc_mm_s2=None):
    """Rise or descend with the flange orientation frozen. Positive distance is up."""

    def plan():
        return plan_vertical_line(kine, start_deg, distance_m, label, vel_mm_s, acc_mm_s2)

    return run_planned_line(interface, kine, plan, during)


def run_flange_line(interface, kine, start_deg, end_pose, label="微调", during=None,
                    vel_mm_s=None, acc_mm_s2=None):
    """Move the flange in a straight line to end_pose. during() can keep the gripper closed."""

    def plan():
        return plan_flange_line(kine, start_deg, end_pose, label, vel_mm_s, acc_mm_s2)

    return run_planned_line(interface, kine, plan, during)


def move_right_joints(interface, current, goal_deg, allow_large, label):
    """Move the right arm. The left arm keeps the joints in current."""
    goal = np.asarray(goal_deg, dtype=float).reshape(7)
    start = np.rad2deg(current[7:])
    delta = float(np.max(np.abs(goal - start)))
    if delta > 40. and not allow_large:
        raise RuntimeError(f"{label}单段 {delta:.1f}°。确认路径安全后加 --allow-large-move --execute。")
    target = current.copy()
    target[7:] = np.deg2rad(goal)
    both = np.array([True] * 14)
    duration = segment_seconds(start, goal)
    print(f"{label}，约 {duration:.1f} s。左臂停住。", flush=True)
    begin = time.monotonic()
    settled = None
    period = 1. / 50.
    while True:
        now = time.monotonic()
        fraction = (now - begin) / duration
        command = (1. - blend(fraction)) * current + blend(fraction) * target
        interface.submit(command, both)
        feedback = interface.feedback()
        error = float(np.max(np.abs(feedback[both] - target[both])))
        if now - begin >= duration and error <= np.deg2rad(0.5):
            settled = now if settled is None else settled
            if now - settled >= 0.5:
                return feedback
        else:
            settled = None
        if now - begin > duration + 30.:
            raise RuntimeError(f"{label}没有到位")
        time.sleep(max(0., period - (time.monotonic() - now)))


def ask_turn(hold):
    prompt = (f"输入 TURN，电钻才顺时针转 {DRILL_SPIN_SEC:g} 秒，"
              f"同时沿孔轴向里 {DRILL_SPIN_FEED_M * 1000:.0f} mm，"
              f"结束后逆时针转 {DRILL_UNWIND_SEC:.1f} 秒。")
    print(prompt, flush=True)
    while True:
        hold()
        ready, _, _ = select.select([sys.stdin], [], [], 0.05)
        if not ready:
            continue
        if sys.stdin.readline().strip() == "TURN":
            return
        print(prompt, flush=True)


def open_clockwise_drill():
    """RS00 on can1. Clockwise is the reverse torque direction used to tighten."""
    from xrobotoolkit_teleop.hardware.interface.rs00_drill import Rs00Drill
    drill = Rs00Drill("can1", 127, 5.0, telemetry=True)
    drill.forward = False
    drill.open()
    print("电钻准备顺时针转。不要同时开 rs00_torque_node。can1 需要已经拉起。", flush=True)
    return drill


def spin_clockwise(drill, interface, current, feed_joints, allow_large, hole_name):
    """Spin and, while it spins, feed along the hole axis into the tile."""
    drill.forward = False
    drill._start()
    if not drill._running:
        raise RuntimeError("电钻没有转起来")
    started = time.monotonic()
    print(f"电钻顺时针转，同时沿孔轴向里 {DRILL_SPIN_FEED_M * 1000:.0f} mm。", flush=True)
    current = move_right_joints(
        interface, current, feed_joints, allow_large,
        f"右臂沿{hole_name}轴向里 {DRILL_SPIN_FEED_M * 1000:.0f} mm")
    if drill.torque_limited:
        raise RuntimeError("电钻扭矩保护已触发，实际扭矩达到 10 N·m，已停转")
    remaining = DRILL_SPIN_SEC - (time.monotonic() - started)
    if remaining > 0.:
        both = np.array([True] * 14)

        def hold():
            if drill.torque_limited:
                raise RuntimeError("电钻扭矩保护已触发，实际扭矩达到 10 N·m，已停转")
            interface.submit(current, both)
            interface.feedback()

        pause_holding(remaining, hold, f"电钻继续顺时针转 {remaining:.1f} 秒。")
    drill.stop()
    print("电钻已关。", flush=True)
    return current


def spin_counterclockwise(drill, interface, current, seconds):
    """Reverse in place so the bit is free before the arm backs out."""
    drill.forward = True
    drill._start()
    if not drill._running:
        raise RuntimeError("电钻没有逆时针转起来")
    both = np.array([True] * 14)

    def hold():
        if drill.torque_limited:
            raise RuntimeError("电钻扭矩保护已触发，实际扭矩达到 10 N·m，已停转")
        interface.submit(current, both)
        interface.feedback()

    pause_holding(seconds, hold, f"电钻逆时针转 {seconds:.1f} 秒。")
    drill.stop()
    drill.forward = False
    print("电钻已关。", flush=True)
    return current


def choose_right_tile(interface, right_kine, current, eye):
    """Perceive both holes once. The same tile number is used for the lower hole."""
    both = np.array([True] * 14)

    def hold():
        interface.submit(current, both)
        interface.feedback()

    while True:
        payload = read_left_perception(
            hold, "holes", ("holes",),
            "已触发右相机 holes，等待瓦片上下孔。",
            "play_right_tiles",
            trigger_topic=RIGHT_TRIGGER, result_topic=RIGHT_RESULT, arm_name="右相机",
            interface=interface)
        try:
            tiles = paired_tiles(payload, "右相机")
        except RuntimeError as exc:
            print(f"{exc}。输入 0 再识别一次。", flush=True)
            ask_number(hold, 0, "输入 0 重新识别。", allow_zero=True)
            continue
        numbered = number_tiles(tiles)
        show_tile_image(payload, numbered, RIGHT_CHOICE_IMAGE, "右相机瓦片结果图")
        choice = ask_number(
            hold, len(numbered),
            f"输入瓦片编号 1 到 {len(numbered)}。输入 0 重新识别。这个编号要和拆的时候一样。",
            allow_zero=True)
        if choice == 0:
            continue
        break
    tile = numbered[choice - 1][1]
    flange = flange_from_joints(right_kine, np.rad2deg(current[7:]), "右臂")
    poses = {}
    for role, role_name in (("upper", "上"), ("lower", "下")):
        camera = pose_from_xyz_quat(tile[role]["xyz_m"], tile[role]["quat_xyzw"])
        poses[role] = flange @ eye @ camera
        if role == "upper":
            poses[role] = adjust_right_upper_hole(poses[role])
        elif role == "lower":
            poses[role] = adjust_right_lower_hole(poses[role])
        print(f"{choice} 号瓦片{role_name}孔，右臂基座 mm "
              f"{np.round(poses[role][:3, 3] * 1000., 1).tolist()}", flush=True)
        if role == "upper":
            print(f"{choice} 号瓦片上孔沿红箭头正方向 {RIGHT_UPPER_RED_M * 1000:.0f} mm，"
                  f"沿绿箭头反方向 {abs(RIGHT_UPPER_GREEN_M) * 1000:.0f} mm。",
                  flush=True)
        elif role == "lower":
            print(f"{choice} 号瓦片下孔沿红箭头正方向 {RIGHT_LOWER_RED_M * 1000:.0f} mm，"
                  f"沿绿箭头反方向 {abs(RIGHT_LOWER_GREEN_M) * 1000:.0f} mm。", flush=True)
    return choice, poses["upper"], poses["lower"]


def seat_drill(interface, right_kine, drill, current, face_deg, hole_pose, allow_large, hole_name,
               outside_m=DRILL_OUTSIDE_M):
    """Face the hole, stop the tip outside_m short, wait for TURN, then return."""
    both = np.array([True] * 14)
    current = move_right_joints(
        interface, current, face_deg, allow_large, f"右臂到{hole_name}正对")
    flange = flange_from_joints(right_kine, np.rad2deg(current[7:]), "右臂")
    goal = flange_for_drill(flange, hole_pose[:3, 3], outside_m)
    solved = solve_left_flange(right_kine, goal, np.rad2deg(current[7:]))
    if solved is None:
        raise RuntimeError(f"{hole_name}电钻塞入逆解失败，停在正对位置")
    tip = goal[:3, 3] + goal[:3, :3] @ DRILL_TIP_IN_FLANGE_M
    distance = float(np.linalg.norm(tip - hole_pose[:3, 3])) * 1000.
    print(f"电钻头停在{hole_name}外 {distance:.0f} mm，姿态保持正对关节。", flush=True)
    current = move_right_joints(
        interface, current, solved, allow_large,
        f"右臂把电钻头送到{hole_name}外 {outside_m * 1000:.0f} mm")
    deeper = feed_along_hole(goal, hole_pose, DRILL_SPIN_FEED_M)
    feed_joints = solve_left_flange(right_kine, deeper, np.rad2deg(current[7:]))
    if feed_joints is None:
        raise RuntimeError(
            f"{hole_name}转动时沿孔轴向里 {DRILL_SPIN_FEED_M * 1000:.0f} mm 的逆解失败，停在孔外")

    def hold():
        interface.submit(current, both)
        interface.feedback()

    ask_turn(hold)
    current = spin_clockwise(drill, interface, current, feed_joints, allow_large, hole_name)
    current = spin_counterclockwise(drill, interface, current, DRILL_UNWIND_SEC)
    current = move_right_joints(
        interface, current, face_deg, allow_large, f"右臂回到{hole_name}正对")
    current = move_right_joints(
        interface, current, RIGHT_RETURN_DEG, allow_large, "右臂回到观察位")
    print("右臂停在观察位。", flush=True)
    return current


def play_screw1_lower(interface, kine, gripper, current, allow_large):
    """After the upper screw is tightened, fetch screw 1 and seat it in the lower hole."""
    both = np.array([True] * 14)

    def hold():
        interface.submit(current, both)
        interface.feedback()

    payload = read_left_perception(
        hold, "workbench", ("workbench", "screws", "holes"),
        "已触发左相机 workbench，等待 5 个孔位姿。", "play_left_screws_again",
        interface=interface)
    show_result_image(payload)
    choice = ask_screw_number(hold)
    if choice != LEFT_INDEX:
        print("这次只接了 1 号螺钉的示教路径，停在观察位。", flush=True)
        return current, False
    flange = flange_from_joints(kine, np.rad2deg(interface.feedback()[:7]))
    hole = None
    for number, _name, item in ordered_screws(payload):
        if number != LEFT_INDEX:
            continue
        camera_pose = pose_from_xyz_quat(item["xyz_m"], item["quat_xyzw"])
        hole = screw_in_base(flange, load_left_eye(), camera_pose)
        break
    if hole is None:
        raise RuntimeError("没有 1 号螺钉位姿，停在观察位")
    grasp = screw1_grasp_pose(kine, hole)
    grasp_joints = solve_left_flange(kine, grasp, SCREW1_GRASP_DEG)
    if grasp_joints is None:
        raise RuntimeError("第 1 号螺钉抓取位的逆解失败，停在观察位")
    _pre_lift_joints, lift_joints = screw1_vertical_joints(kine)
    steps = [
        (SCREW1_APPROACH_DEG, 4, 1000, "左臂到第 1 号螺钉接近位", False),
        (grasp_joints, 4, 1000,
         f"左臂到第 1 号螺钉抓取位，竖直上升 {SCREW1_GRASP_LIFT_M * 1000:.1f} mm", True),
    ]
    for goal, rotation, opening, label, pause_then_close in steps:
        current = move_left_joints(
            interface, current, goal, allow_large, label, right_hold=True)
        settle_gripper(gripper, rotation, opening, hold)
        if pause_then_close:
            pause_holding(SCREW4_GRASP_PAUSE_SEC, hold,
                          f"抓取位停 {SCREW4_GRASP_PAUSE_SEC:.0f} 秒。")
            settle_gripper(gripper, rotation, SCREW1_CLOSE_OPENING, hold)
    for index, goal in enumerate(SCREW1_POST_GRASP_DEG, 1):
        current = move_left_joints(
            interface, current, goal, allow_large,
            f"左臂到第 1 号螺钉抓取后调整 {index}", right_hold=True)
        settle_gripper(gripper, 4, SCREW1_POST_GRASP_OPENING, hold)
    last_adjustment = len(SCREW1_POST_GRASP_DEG)
    print(f"左臂从抓取后调整 {last_adjustment} 沿基座竖直上升 "
          f"{SCREW1_LIFT_M * 1000:.0f} mm，{GRASP_LIFT_VEL_MM_S:.0f} mm/s。"
          f"姿态保持调整 {last_adjustment}。", flush=True)
    if not run_vertical_line(
            interface, kine, np.rad2deg(current[:7]), SCREW1_LIFT_M,
            f"左臂从抓取后调整 {last_adjustment} 竖直上升 "
            f"{SCREW1_LIFT_M * 1000:.0f} mm",
            vel_mm_s=GRASP_LIFT_VEL_MM_S):
        raise RuntimeError(
            f"第 1 号螺钉抓取后调整 {last_adjustment} 竖直上升 "
            f"{SCREW1_LIFT_M * 1000:.0f} mm 没有到位，停在调整 {last_adjustment}")
    current = interface.feedback()
    current = ensure_screw_held_at_lift(
        interface, kine, gripper, current, both, allow_large, "第 1 号螺钉",
        grasp_joints, SCREW1_POST_GRASP_DEG[:-1][::-1], SCREW1_POST_GRASP_DEG,
        SCREW1_CLOSE_OPENING, SCREW1_POST_GRASP_OPENING, SCREW1_LIFT_M, True)
    settle_gripper(gripper, 3, SCREW1_POST_GRASP_OPENING, hold)
    for index in range(SCREW4_LIFT_INDEX + 1, TILE_LOOK_INDEX + 1):
        rotation, _opening = SCREW4_GRIP[index]
        label = "左臂沿第 4 号螺钉的后续路径"
        if index >= TILE_LOOK_INDEX - 1:
            label += "。从下螺丝孔正对前 2 个点起用五次多项式插值到正对位置，两端速度和加速度为零"
        current = move_left_joints(
            interface, current, SCREW4_DEG[index], allow_large, label, right_hold=True)
        settle_gripper(gripper, rotation, SCREW1_POST_GRASP_OPENING, hold)
    while True:
        payload = read_left_perception(
            hold, "tile_pair", ("tile_pair",),
            "已触发左相机 tile_pair，等待瓦片下孔。", "play_left_lower_tile",
            interface=interface)
        numbered = number_tiles(paired_tiles(payload))
        show_tile_image(payload, numbered)
        picked = ask_number(
            hold, len(numbered),
            f"输入瓦片编号 1 到 {len(numbered)}，正对用下孔绿箭头，塞入用这个下孔的位姿。输入 0 重新识别。",
            allow_zero=True)
        if picked == 0:
            continue
        break
    tile = numbered[picked - 1][1]
    camera = pose_from_xyz_quat(tile["lower"]["xyz_m"], tile["lower"]["quat_xyzw"])
    look = flange_from_joints(kine, np.rad2deg(current[:7]))
    lower_hole = screw_in_base(look, load_left_eye(), camera)
    print(f"瓦片 {picked} 下孔左臂基座 XYZABC（毫米、度）{xyzabc_text(kine, lower_hole)}",
          flush=True)
    facing = flange_from_joints(kine, LEFT_LOWER_FACE_DEG)
    shifted = shift_flange_along_hole_green(facing, lower_hole, LOWER_FACE_GREEN_M)
    solved_face = solve_left_flange(kine, shifted, LEFT_LOWER_FACE_DEG)
    if solved_face is None:
        raise RuntimeError("下螺丝孔正对位置沿绿箭头反方向 2 mm 的逆解失败，停在瓦片观察位")
    current = move_left_joints(
        interface, current, solved_face, allow_large,
        "左臂到下螺丝孔正对位置，沿绿箭头反方向 2 mm，"
        "五次多项式插值，两端速度和加速度为零",
        right_goal=RIGHT_LOWER_STANDBY_DEG)
    settle_gripper(gripper, 4, SCREW1_POST_GRASP_OPENING, hold)
    current = insert_held_screw(
        interface, kine, gripper, current, both, lower_hole, allow_large,
        "下螺丝孔", right_hold=True, green_m=LOWER_INSERT_GREEN_M,
        red_m=LOWER_INSERT_RED_M, pitch_deg=0.0, straight=True,
        hold_opening=SCREW1_POST_GRASP_OPENING, align_hole="lower",
        post_green_m=LOWER_POST_ALIGN_GREEN_M, post_red_m=LOWER_POST_ALIGN_RED_M)
    current = move_left_joints(
        interface, current, LEFT_LOWER_FACE_DEG, allow_large,
        "左臂拧完下螺丝，夹爪打开后回到下螺丝孔正对位置", right_hold=True)
    settle_gripper(gripper, TILE_SPIN_DEG, 1000, hold)
    current = move_left_joints(
        interface, current, RETURN_BEFORE_22_DEG, allow_large,
        "左臂回到第 22 点前", right_hold=True)
    settle_gripper(gripper, 4, 1000, hold)
    for point, row in enumerate(LEFT_SOLO_DEG[SCREW_LOOK_INDEX - 2:SCREW_LOOK_INDEX - 1], SCREW_LOOK_INDEX - 1):
        current = move_left_joints(
            interface, current, row, allow_large, f"左臂回到第 {point} 点", right_hold=True)
        settle_gripper(gripper, 4, 1000, hold)
    current = move_right_joints(
        interface, current, RIGHT_RETURN_DEG, allow_large, "右臂回到感知观察位")
    return current, True


def tighten_installed_tile(interface, kine, right_kine, gripper, current, allow_large):
    """Tighten the upper screw, seat screw 1 in the lower hole, then tighten that too."""
    eye = load_right_eye()
    choice, upper, lower = choose_right_tile(interface, right_kine, current, eye)
    drill = open_clockwise_drill()
    try:
        current = seat_drill(
            interface, right_kine, drill, current, UPPER_FACE_DEG, upper,
            allow_large, "上螺丝孔", UPPER_DRILL_OUTSIDE_M)
        current, seated = play_screw1_lower(interface, kine, gripper, current, allow_large)
        if not seated:
            return current
        print(f"右臂下孔沿用第一次识别的 {choice} 号瓦片，不再识别。", flush=True)
        current = seat_drill(
            interface, right_kine, drill, current, LOWER_FACE_DEG, lower,
            allow_large, "下螺丝孔")
        return current
    finally:
        drill.stop()
        drill.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--allow-large-move", action="store_true")
    parser.add_argument("--robot-ip", default="192.168.1.190")
    args = parser.parse_args()
    if not (len(LEFT_SOLO_DEG) == len(LEFT_SOLO_GRIP) == len(RIGHT_DEG)):
        raise RuntimeError("左右臂点数和夹爪指令数量不一致")
    directory, urdf = build_marvin_urdf()
    with directory:
        lower, upper = joint_limits(urdf)
    check_limits(lower, upper)
    if END_INDEX < SCREW_LOOK_INDEX:
        print(f"本次跑第 {START_INDEX} 点到第 {END_INDEX} 点，到第 {END_INDEX} 点后停下，"
              "不进观察位识别。", flush=True)
    else:
        if START_INDEX <= 1:
            print(f"本次从第 {START_INDEX} 点跑到第 {END_INDEX} 点。"
                  f"第 {SCREW_LOOK_INDEX} 点是螺钉观察位。", flush=True)
        else:
            print(f"本次第 1 点到第 {START_INDEX - 1} 点不跑，从第 {START_INDEX} 点开始。",
                  flush=True)
        print(f"第 {SCREW_LOOK_INDEX + 1}、{SCREW_LOOK_INDEX + 2} 点只动左臂。"
              f"第 {RIGHT_RETURN_INDEX} 点右臂识别瓦片，上孔电钻拧紧后再让左臂取 1 号螺钉塞下孔，"
              "最后右臂拧下孔。",
              flush=True)
        print("4 号和 1 号在抬起 40 mm 后用 grasp 确认。没抓住就松开，"
              "回到抓取位重抓并再走后面的点，最多 3 次。"
              "上下孔塞入前，夹爪先停在孔外 60 mm，也就是塞入点沿孔轴向外 25 mm，"
              "在那里用 align 对齐后再向里塞入。",
              flush=True)
    descend_mm = DESCEND_M * 1000.
    left_descend_mm = LEFT_DESCEND_M * 1000.
    outside_mm = INSERT_SCREW_LENGTH_M * 1000.
    green_mm = abs(INSERT_GREEN_M) * 1000.
    closer_mm = (INSERT_SCREW_LENGTH_M - INSERT_SPIN_FEED_M) * 1000.
    lower_closer_mm = (INSERT_SCREW_LENGTH_M - LOWER_INSERT_SPIN_FEED_M) * 1000.
    pitch_word = "下降" if INSERT_RED_PITCH_DEG < 0 else "抬起"
    for index, (row, grip, right) in enumerate(zip(LEFT_SOLO_DEG, LEFT_SOLO_GRIP, RIGHT_DEG), 1):
        text = "左 " + ", ".join(f"{value:.3f}" for value in row)
        if index < START_INDEX or index > END_INDEX:
            print(f"  {index}: {text}；本次不跑", flush=True)
            continue
        if right is not None:
            text += "；右 " + ", ".join(f"{value:.3f}" for value in right)
        else:
            text += "；右臂不动"
        if grip is None:
            print(f"  {index}: {text}", flush=True)
        elif index == POINT4_INDEX:
            print(f"  {index}: {text}；沿红箭头反方向 {POINT4_AGAINST_RED_M * 1000:.0f} mm；"
                  f"夹爪转到 {grip[0]}°，开合 {grip[1]}", flush=True)
        elif index == LINE_67_INDEX:
            print(f"  {index}: 用第 9 点示教姿态沿基座竖直上升 {POINT7_LIFT_M * 1000:.0f} mm，"
                  f"姿态保持第 9 点；夹爪转到 {grip[0]}°，开合 {grip[1]}", flush=True)
        elif index == LINE_TO_INDEX:
            print(f"  {index}: {text}；法兰竖直下降 {POINT5_DROP_M * 1000:.0f} mm；"
                  f"夹爪转到 {grip[0]}°，开合 {grip[1]}，"
                  f"停 {POINT5_PAUSE_SEC:.0f} 秒后开合 {POINT5_AFTER_OPENING}，"
                  f"开合到 {POINT5_MIN_OPENING} 以上才走下一步", flush=True)
        elif index == SCREW_LOOK_INDEX:
            print(f"  {index}: {text}；夹爪转到 {grip[0]}°，开合 {grip[1]}；"
                  "到位后左相机识别螺钉并打开结果图。输入编号后先到抓取准备位，"
                  "再用感知到的孔规划抓取。接近都是孔正上方 60 mm，"
                  f"沿基座竖直下降 {descend_mm:.0f} mm，抓住后竖直上升 30 mm，这两段姿态不变。"
                  f"第 1 号沿工作台 -Y 加 {abs(LEFT_GREEN_M) * 1000:.0f} mm、"
                  f"绕 +Z 逆时针 {LEFT_Z_CCW_DEG:.0f}°，下降 {left_descend_mm:.0f} mm，开合收到 480。"
                  f"第 4 号走示教关节：接近位、抓取位，"
                  f"停 1 秒再开合 {SCREW4_CLOSE_OPENING}，再走 4 个调整点并保持 "
                  f"4° / {SCREW4_POST_GRASP_OPENING}，随后保持调整 4 的姿态竖直上升 "
                  f"{SCREW4_POST_GRASP_LIFT_M * 1000:.0f} mm，"
                  f"{GRASP_LIFT_VEL_MM_S:.0f} mm/s，"
                  f"瓦片观察位识别上孔，输入 0 重新识别，"
                  f"识别结果沿绿箭头正方向 {UPPER_HOLE_GREEN_M * 1000:g} mm，"
                  f"沿红箭头反方向 {abs(UPPER_HOLE_RED_M) * 1000:g} mm，"
                  f"正对位置沿绿箭头反方向 "
                  f"{abs(UPPER_FACE_GREEN_M) * 1000:.0f} mm，塞入目标再沿绿箭头反方向 {green_mm:.0f} mm，"
                  f"绕红箭头{pitch_word} {abs(INSERT_RED_PITCH_DEG):.1f}°，"
                  f"绕孔轴 {INSERT_ROLL_DEG:.0f}°，法兰 +Y 沿红箭头，夹爪水平，"
                  f"夹爪末端停在孔外 {outside_mm:.0f} mm 再塞入。"
                  f"转到 {TILE_SPIN_DEG}° 时旋转速度减半，并用 {SPIN_FEED_SEC:g} 秒沿孔轴直线靠近，"
                  f"孔外距离从 {outside_mm:.0f} mm 收到 {closer_mm:g} mm",
                  flush=True)
        elif index == RIGHT_RETURN_INDEX:
            print(f"  {index}: {text}；夹爪转到 {grip[0]}°，开合 {grip[1]}；"
                  f"到位后右相机识别上下孔。上孔沿红箭头正方向 {RIGHT_UPPER_RED_M * 1000:.0f} mm、"
                  f"绿箭头反方向 {abs(RIGHT_UPPER_GREEN_M) * 1000:.0f} mm，"
                  "再到正对关节，电钻头停在孔外 17 mm，"
                  f"输入 TURN 后顺时针转 {DRILL_SPIN_SEC:g} 秒，"
                  f"同时沿孔轴向里 {DRILL_SPIN_FEED_M * 1000:.0f} mm，"
                  f"回到正对前逆时针转 {DRILL_UNWIND_SEC:.1f} 秒，再回到正对和观察位。"
                  f"然后左臂识别螺钉，1 号到示教抓取位，开合收到 {SCREW1_CLOSE_OPENING}，"
                  f"再走 {len(SCREW1_POST_GRASP_DEG)} 个调整点并保持 "
                  f"4° / {SCREW1_POST_GRASP_OPENING}，"
                  f"从最后一个调整点沿基座竖直上升 {SCREW1_LIFT_M * 1000:.0f} mm，"
                  f"{GRASP_LIFT_VEL_MM_S:.0f} mm/s，姿态不变，在抬起位确认抓住后再继续。"
                  "瓦片观察位识别下孔，正对位置沿绿箭头反方向 2 mm，塞入用感知的下孔位姿，"
                  f"沿绿箭头反方向 {abs(LOWER_INSERT_GREEN_M) * 1000:.0f} mm、"
                  f"红箭头反方向 {abs(LOWER_INSERT_RED_M) * 1000:.0f} mm，"
                  f"孔外 {outside_mm:.0f} mm，绕孔轴 {INSERT_ROLL_DEG:.0f}°，"
                  "法兰 +Y 沿红箭头，夹爪水平，从正对位置沿直线运动过去，"
                  f"转到 {TILE_SPIN_DEG}° 时用 {SPIN_FEED_SEC:g} 秒收到 {lower_closer_mm:g} mm，"
                  f"松开后回到下螺丝孔正对关节，先到第 22 点前的过渡关节，"
                  f"回到第 {SCREW_LOOK_INDEX - 1} 点就停下，不再去第 {SCREW_LOOK_INDEX} 点。"
                  "左臂到下孔正对时右臂同时到 "
                  "-81.806, -66.797, 77.589, -101.305, 15.960, -0.410, 16.417，"
                  "左臂回到第 22 点后右臂回到感知观察位，再塞入下孔。"
                  "右臂下孔沿用第一次识别，"
                  f"沿红箭头正方向 {RIGHT_LOWER_RED_M * 1000:.0f} mm、"
                  f"绿箭头反方向 {abs(RIGHT_LOWER_GREEN_M) * 1000:.0f} mm，"
                  f"孔外 {DRILL_OUTSIDE_M * 1000:.0f} mm，TURN 后顺时针转 {DRILL_SPIN_SEC:g} 秒，"
                  f"同时沿孔轴向里 {DRILL_SPIN_FEED_M * 1000:.0f} mm，"
                  f"回到正对前逆时针转 {DRILL_UNWIND_SEC:.1f} 秒，再回到正对和观察位。",
                  flush=True)
        elif POINT6_INDEX <= index <= POINT9_INDEX:
            print(f"  {index}: 第 {index - 1} 点沿基座竖直上升 {POINT6_LIFT_M * 1000:.0f} mm，"
                  f"法兰直线，姿态不变；夹爪转到 {grip[0]}°，开合 {grip[1]}", flush=True)
        else:
            print(f"  {index}: {text}；夹爪转到 {grip[0]}°，开合 {grip[1]}", flush=True)
    print("第 4 点关节运动放慢一倍。第 22 点到第 23 点速度加快一倍。"
          "第 5 点走关节插值。"
          f"第 6 到第 9 点各沿基座竖直上升 {POINT6_LIFT_M * 1000:.0f} mm，法兰直线，"
          f"姿态保持上一点，{POINT47_VEL_MM_S:.0f} mm/s。"
          "第 6 点在第 5 点上方 3 mm，之后每一点再升 3 mm。"
          f"第 {LINE_67_INDEX - 1} 点到第 {LINE_67_INDEX} 点沿基座竖直上升 "
          f"{POINT7_LIFT_M * 1000:.0f} mm，姿态用第 9 点示教法兰并保持不变，"
          f"{POINT47_VEL_MM_S:.0f} mm/s。其余点仍是原来的速度。",
          flush=True)
    print("先退出遥操作和 MarvinPlatform。退出时按当时实测关节停住，保持位置模式。", flush=True)
    if not args.execute:
        print(f"只打印这{len(LEFT_SOLO_DEG)}段。加 --execute 才会运动。", flush=True)
        return
    interface = MarvinInterface(
        default_sdk_root(), args.robot_ip, lower, upper, enable_motion=False,
        control_rate_hz=50., speed_ratio=LEFT_SPEED_RATIO,
        speed_deg_s=LEFT_SPEED_DEG_S, acceleration_deg_s2=LEFT_ACCEL_DEG_S2,
        max_tracking_error_deg=8., timeout_sec=1.)
    gripper = None
    try:
        measured = interface.start()
        current = measured.copy()
        previous_left = np.rad2deg(measured[:7])
        largest = 0.
        if END_INDEX >= SCREW_LOOK_INDEX:
            preflight_kine = load_left_kine(default_sdk_root())
            _screw4_pre_lift, screw4_lift = screw4_vertical_joints(preflight_kine)
            _screw1_pre_lift, screw1_lift = screw1_vertical_joints(preflight_kine)
            chain = (
                list(LEFT_SOLO_DEG[START_INDEX - 1:SCREW_LOOK_INDEX])
                + list(SCREW4_DEG[:SCREW4_LIFT_INDEX])
                + [screw4_lift]
                + list(SCREW4_DEG[SCREW4_LIFT_INDEX + 1:])
                + [TILE_RETREAT_DEG]
                + list(LEFT_SOLO_DEG[SCREW_LOOK_INDEX:])
                + [SCREW1_APPROACH_DEG, SCREW1_GRASP_DEG]
                + list(SCREW1_POST_GRASP_DEG)
                + [screw1_lift]
                + list(SCREW4_DEG[SCREW4_LIFT_INDEX + 1:TILE_LOOK_INDEX + 1])
                + [LEFT_LOWER_FACE_DEG, RETURN_BEFORE_22_DEG]
                + list(LEFT_SOLO_DEG[SCREW_LOOK_INDEX - 2:SCREW_LOOK_INDEX - 1])
            )
        else:
            chain = list(LEFT_SOLO_DEG[START_INDEX - 1:END_INDEX])
        for row in chain:
            largest = max(largest, float(np.max(np.abs(row - previous_left))))
            previous_left = row
        if END_INDEX >= 11:
            previous_right = np.rad2deg(measured[7:])
            for right in RIGHT_DEG[START_INDEX - 1:END_INDEX]:
                if right is None:
                    continue
                goal = np.asarray(right, dtype=float)
                largest = max(largest, float(np.max(np.abs(goal - previous_right))))
                previous_right = goal
            for face in (UPPER_FACE_DEG, LOWER_FACE_DEG, RIGHT_LOWER_STANDBY_DEG):
                largest = max(largest, float(np.max(np.abs(face - RIGHT_RETURN_DEG))))
        print(f"单段最大 {largest:.1f}°。", flush=True)
        if largest > 40. and not args.allow_large_move:
            print("单段超过 40°。确认路径安全后加 --allow-large-move --execute。", flush=True)
            return
        current = interface.begin_motion()
        gripper = RgdSerial(
            LEFT_PORT, force=GRIP_FORCE, speed=50,
            rotate_force=GRIP_ROTATE_FORCE, rotate_speed=GRIP_ROTATE_SPEED)

        def pump():
            interface.submit(current, np.zeros(14, dtype=bool))
            interface.feedback()

        print(f"准备左夹爪。这次不改旋转，到第 {START_INDEX} 点再按该点开合。", flush=True)
        gripper.activate(progress=pump, home_rotation=None)

        def set_ratio(robot, _dcss):
            robot.set_vel_acc(arm="A", velRatio=LEFT_SPEED_RATIO, AccRatio=LEFT_SPEED_RATIO)

        interface.exclusive(set_ratio)
        current = interface.feedback()

        def command_gripper(rotation, opening):
            print(f"左夹爪转到 {rotation}°，开合到 {opening}。未到位就继续下发，不报错。", flush=True)
            announced = time.monotonic()
            while True:
                gripper.set_absolute_rotation(int(rotation))
                gripper._grip_target = None
                gripper.set_opening(int(opening))
                interface.submit(current, mask)
                interface.feedback()
                status = gripper.status()
                if (abs(status["rotation_deg"] - rotation) <= GRIP_ROTATION_TOL_DEG
                        and abs(status["position"] - opening) <= GRIP_OPENING_TOL):
                    print(f"夹爪到位：旋转 {status['rotation_deg']}°，开合 {status['position']}。",
                          flush=True)
                    return
                if time.monotonic() - announced >= 1.:
                    print(f"夹爪继续前往 {int(rotation)}° / {int(opening)}："
                          f"旋转 {status['rotation_deg']}°，开合 {status['position']}。", flush=True)
                    announced = time.monotonic()
                time.sleep(period)


        kine = load_left_kine(default_sdk_root())
        period = 1. / 50.
        mask = np.array([True] * 7 + [False] * 7)
        for index, (row, grip, right) in enumerate(zip(LEFT_SOLO_DEG, LEFT_SOLO_GRIP, RIGHT_DEG), 1):
            if index < START_INDEX or index > END_INDEX:
                continue
            move_right = right is not None
            point_mask = np.array([True] * 7 + ([True] * 7 if move_right else [False] * 7))
            if not move_right:
                right = None
            if index == POINT4_INDEX:
                row = point4_against_red_joints(kine)
            if index == LINE_TO_INDEX:
                row = point5_dropped_joints(kine)
            if POINT6_INDEX <= index <= POINT9_INDEX:
                print(f"第 {index - 1} 点到第 {index} 点沿基座竖直上升 "
                      f"{POINT6_LIFT_M * 1000:.0f} mm，法兰直线，"
                      f"姿态保持第 {index - 1} 点，{POINT47_VEL_MM_S:.0f} mm/s。",
                      flush=True)
                if not run_vertical_line(
                        interface, kine, np.rad2deg(current[:7]), POINT6_LIFT_M,
                        f"第 {index - 1} 点到第 {index} 点",
                        vel_mm_s=POINT47_VEL_MM_S):
                    raise RuntimeError(f"第 {index - 1} 点到第 {index} 点直线没有到位")
                current = interface.feedback()
            elif index == LINE_67_INDEX:
                taught = flange_from_joints(kine, LEFT_SOLO_DEG[POINT9_INDEX - 1])
                live_deg = np.rad2deg(current[:7])
                live = flange_from_joints(kine, live_deg)
                aligned = np.array(live, dtype=float, copy=True)
                aligned[:3, :3] = taught[:3, :3]
                turned = taught[:3, :3].T @ live[:3, :3]
                angle_deg = float(np.degrees(np.arccos(
                    np.clip((np.trace(turned) - 1.0) / 2.0, -1.0, 1.0))))
                if angle_deg > 0.5:
                    if solve_left_flange(kine, aligned, live_deg) is None:
                        raise RuntimeError("第 9 点示教姿态在当前位置逆解失败，停在第 9 点")
                    print(f"第 9 点改成示教姿态，位置不动，夹角 {angle_deg:.2f}°。", flush=True)
                    if not run_flange_line(
                            interface, kine, live_deg, aligned, "第 9 点示教姿态",
                            vel_mm_s=POINT47_VEL_MM_S):
                        raise RuntimeError("第 9 点示教姿态没有到位")
                    current = interface.feedback()
                print(f"第 9 点到第 10 点沿基座竖直上升 "
                      f"{POINT7_LIFT_M * 1000:.0f} mm，"
                      f"姿态保持第 9 点示教法兰，{POINT47_VEL_MM_S:.0f} mm/s。",
                      flush=True)
                if not run_vertical_line(
                        interface, kine, np.rad2deg(current[:7]), POINT7_LIFT_M,
                        "第 9 点到第 10 点",
                        vel_mm_s=POINT47_VEL_MM_S):
                    raise RuntimeError("第 9 点到第 10 点直线没有到位")
                current = interface.feedback()
            else:
                target = current.copy()
                target[:7] = np.deg2rad(row)
                duration = segment_seconds(np.rad2deg(current[:7]), row)
                if index == POINT4_INDEX:
                    duration *= 2.0
                elif index == SCREW_LOOK_INDEX:
                    duration *= 0.5
                if right is not None:
                    target[7:] = np.deg2rad(right)
                    duration = max(duration, segment_seconds(np.rad2deg(current[7:]), right))
                    left_move = float(np.max(np.abs(row - np.rad2deg(current[:7]))))
                    if left_move < 0.5:
                        print(f"第 {index} 点左臂停住，右臂继续走，约 {duration:.1f} s", flush=True)
                    else:
                        print(f"移动到第 {index} 点，左右臂一起走，约 {duration:.1f} s", flush=True)
                else:
                    if index == POINT4_INDEX:
                        note = f"，沿红箭头反方向 {POINT4_AGAINST_RED_M * 1000:.0f} mm"
                    elif index == LINE_TO_INDEX:
                        note = f"，竖直下降 {POINT5_DROP_M * 1000:.0f} mm"
                    elif index == SCREW_LOOK_INDEX:
                        note = "，第 22 点到第 23 点速度加快一倍"
                    else:
                        note = ""
                    print(f"移动到左臂第 {index} 点{note}，约 {duration:.1f} s", flush=True)
                begin = time.monotonic()
                settled = None
                while True:
                    now = time.monotonic()
                    fraction = (now - begin) / duration
                    command = (1. - blend(fraction)) * current + blend(fraction) * target
                    interface.submit(command, point_mask)
                    feedback = interface.feedback()
                    error = float(np.max(np.abs(feedback[point_mask] - target[point_mask])))
                    if now - begin >= duration and error <= np.deg2rad(0.5):
                        settled = now if settled is None else settled
                        if now - settled >= 0.5:
                            current = feedback
                            break
                    else:
                        settled = None
                    if now - begin > duration + 10.:
                        raise RuntimeError(f"第 {index} 点没有到位")
                    time.sleep(max(0., period - (time.monotonic() - now)))
            if grip is not None:
                rotation, opening = grip
                saved_mask = mask
                mask = point_mask
                command_gripper(rotation, opening)
                mask = saved_mask
                if index == LINE_TO_INDEX:
                    print(f"第 5 点停 {POINT5_PAUSE_SEC:.0f} 秒。", flush=True)
                    hold_until = time.monotonic() + POINT5_PAUSE_SEC
                    while time.monotonic() < hold_until:
                        interface.submit(current, mask)
                        interface.feedback()
                        time.sleep(period)
                    command_gripper(rotation, POINT5_AFTER_OPENING)
                    print(f"等到夹爪开合到 {POINT5_MIN_OPENING} 以上再走下一步。", flush=True)
                    announced = time.monotonic()
                    while True:
                        gripper.set_absolute_rotation(int(rotation))
                        gripper._grip_target = None
                        gripper.set_opening(int(POINT5_AFTER_OPENING))
                        interface.submit(current, mask)
                        interface.feedback()
                        status = gripper.status()
                        if status["position"] >= POINT5_MIN_OPENING:
                            print(f"夹爪开合 {status['position']}，继续下一步。", flush=True)
                            break
                        if time.monotonic() - announced >= 1.:
                            print(f"夹爪开合 {status['position']}，还没到 {POINT5_MIN_OPENING}。",
                                  flush=True)
                            announced = time.monotonic()
                        time.sleep(period)
            if index == SCREW_LOOK_INDEX:
                current = grasp_selected_screw(
                    interface, kine, gripper, current, mask, args.allow_large_move)
            if index == RIGHT_RETURN_INDEX:
                right_kine = load_right_kine(default_sdk_root())
                current = tighten_installed_tile(
                    interface, kine, right_kine, gripper, current, args.allow_large_move)
        if END_INDEX < SCREW_LOOK_INDEX:
            print(f"第 {START_INDEX} 点到第 {END_INDEX} 点已到。", flush=True)
        else:
            print(f"第 {START_INDEX} 点及之后已到。右臂上孔和下孔都已回到观察位。",
                  flush=True)
    finally:
        release_hardware(gripper, interface)


def release_hardware(gripper, interface):
    """Close the gripper, then hold the arm. A gripper error must not skip the hold."""
    grip_error = None
    if gripper is not None:
        try:
            gripper.close()
        except Exception as exc:  # noqa: BLE001
            grip_error = exc
            print(f"夹爪关闭失败：{exc}", flush=True)
    hold_error = None
    if interface is not None:
        try:
            interface.close()
        except Exception as exc:  # noqa: BLE001
            hold_error = exc
            print(f"退出时没能确认机械臂停在实测关节：{exc}", flush=True)
    if grip_error is not None or hold_error is not None:
        print("保持未能全部确认，没有继续动作。", flush=True)


if __name__ == "__main__":
    try:
        main()
    except AlignAbort as exc:
        print(str(exc), flush=True)
        sys.exit(1)
