"""Position-mode hardware transport for the staged installation recipe."""

import importlib.util
import math
import time

import numpy as np

from install_right_point21 import CONTROLLER_IP, LEFT_GRIPPER


_ARM = {"left": (0, "A"), "right": (1, "B")}
_PERIOD = 0.02
_MAX_SPEED = 15.0
_MAX_ACCEL = 20.0
_SETTLE = 0.5


class Hardware:
    def __init__(self, legacy):
        self.src = legacy
        directory, urdf = legacy.build_marvin_urdf()
        with directory:
            low, high = map(np.rad2deg, legacy.joint_limits(urdf))
        self.limits = {arm: (low[i*7:i*7+7], high[i*7:i*7+7]) for arm, (i, _) in _ARM.items()}
        spec = importlib.util.spec_from_file_location("kxd_install_sdk", legacy.default_sdk_root() / "SDK_PYTHON/fx_robot.py")
        sdk = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sdk)
        self.robot, self.dcss = sdk.Marvin_Robot(), sdk.DCSS()
        self.frames = {}
        self.driven = set()
        self.kinematics = {}
        self.gripper = None

    def __enter__(self):
        if not self.robot.connect(CONTROLLER_IP):
            raise RuntimeError("Marvin UDP is already in use or the controller is offline")
        try:
            if hasattr(self.robot, "local_log_switch"):
                self.robot.local_log_switch("0")
            self._send({})
        except BaseException:
            self.robot.release_robot()
            raise
        return self

    def __exit__(self, kind, value, exc):
        try:
            if kind is not None and self.driven:
                try:
                    stationary = {}
                    for arm, (q, _, mode) in self._feedback(tuple(self.driven)).items():
                        if mode == 1:
                            stationary[arm] = q
                    if stationary:
                        self._send(stationary)
                except Exception:
                    pass
        finally:
            try:
                if self.gripper is not None:
                    self.gripper.close()
            finally:
                self.robot.release_robot()

    def _checked(self, arm, q):
        lo, hi = self.limits[arm]
        q = np.asarray(q, dtype=float)
        if q.shape != (7,) or not np.isfinite(q).all() or np.any(q < lo) or np.any(q > hi) or abs(q[5]) > 60:
            raise RuntimeError(f"{arm} joint or J6 limit violated")
        return q

    def _feedback(self, arms):
        deadline = time.monotonic() + 0.65
        while time.monotonic() < deadline:
            data = self.robot.subscribe(self.dcss)
            if data and all(data["outputs"][_ARM[arm][0]]["frame_serial"] not in (0, self.frames.get(arm))
                            for arm in arms):
                result = {}
                for arm in arms:
                    index = _ARM[arm][0]
                    out, state = data["outputs"][index], data["states"][index]
                    self.frames[arm] = out["frame_serial"]
                    if state["err_code"] or state["cur_state"] not in (0, 1):
                        raise RuntimeError(f"{arm} is faulted or in an unsupported mode")
                    dq = np.asarray(out["fb_joint_vel"], dtype=float)
                    if dq.shape != (7,) or not np.isfinite(dq).all():
                        raise RuntimeError("joint velocity feedback is invalid")
                    result[arm] = self._checked(arm, out["fb_joint_pos"]), dq, state["cur_state"]
                return result
            time.sleep(0.002)
        raise RuntimeError("controller feedback stopped advancing")

    def read(self, arm):
        q, dq, _ = self._feedback((arm,))[arm]
        if np.max(np.abs(dq)) > _SETTLE:
            raise RuntimeError(f"{arm} is not stationary")
        return q

    def _send(self, goals, seed=False, enable=()):
        # OnSetSend queues one packet. Joint fields written before OnClearSet
        # are dropped, and send_cmd then returns false.
        deadline = time.monotonic() + 0.25
        while True:
            if self.robot.clear_set():
                for arm, q in goals.items():
                    native = _ARM[arm][1]
                    if seed:
                        self.robot.set_vel_acc(native, 12, 12)
                    self.robot.set_joint_cmd_pose(native, self._checked(arm, q).tolist())
                    if arm in enable:
                        self.robot.set_state(native, 1)
                if self.robot.send_cmd():
                    return
            if time.monotonic() >= deadline:
                raise RuntimeError("position command was not sent")
            time.sleep(0.001)

    def _enable(self, starts):
        feedback = self._feedback(tuple(starts))
        if any(np.max(np.abs(q - starts[arm])) > _SETTLE or np.max(np.abs(dq)) > _SETTLE
               for arm, (q, dq, _) in feedback.items()):
            raise RuntimeError("arm changed before position-mode handoff")
        self.driven.update(starts)
        self._send(starts, seed=True)
        enable = [arm for arm, (_, _, mode) in feedback.items() if mode == 0]
        if enable:
            self._send(starts, enable=enable)
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            measured = self._feedback(tuple(starts))
            if any(np.max(np.abs(q - starts[arm])) > _SETTLE for arm, (q, _, _) in measured.items()):
                raise RuntimeError("arm drifted during position-mode handoff")
            if all(mode == 1 for _, _, mode in measured.values()):
                return
        raise RuntimeError("controller did not reach position mode")

    def _tracking(self, goals):
        measured = self._feedback(tuple(goals))
        for arm, (q, dq, mode) in measured.items():
            if mode != 1 or np.max(np.abs(q - goals[arm])) > 5.0 or np.max(np.abs(dq)) > 20.0:
                raise RuntimeError(f"{arm} position/velocity tracking exceeded its guard")
        return all(np.max(np.abs(q - goals[arm])) <= _SETTLE and np.max(np.abs(dq)) <= _SETTLE
                   for arm, (q, dq, _) in measured.items())

    def _finish(self, goals):
        deadline = time.monotonic() + 4
        settled = None
        while time.monotonic() < deadline:
            self._send(goals)
            now = time.monotonic()
            if self._tracking(goals):
                settled = now if settled is None else settled
                if now - settled >= 0.3:
                    return
            else:
                settled = None
            time.sleep(max(0, _PERIOD - (time.monotonic() - now)))
        raise RuntimeError("trajectory did not settle on measured feedback")

    def _move(self, requested):
        goals = {arm: self._checked(arm, q) for arm, q in requested.items()}
        start = {arm: self.read(arm) for arm in goals}
        distance = max(float(np.max(np.abs(q - start[arm]))) for arm, q in goals.items())
        if distance <= _SETTLE:
            return
        # Audited consecutive points can exceed 90° (e.g. 11→12, 22→23). Split
        # into equal joint-space hops so each segment stays inside the envelope.
        if distance > 90:
            hops = int(math.ceil(distance / 90.0))
            if hops > 3:
                raise RuntimeError("reviewed taught segment exceeds its joint travel envelope")
            for hop in range(1, hops + 1):
                frac = hop / hops
                waypoint = {arm: start[arm] + (goals[arm] - start[arm]) * frac for arm in goals}
                self._move_once(waypoint)
            return
        self._move_once(goals)

    def _move_once(self, goals):
        start = {arm: self.read(arm) for arm in goals}
        distance = max(float(np.max(np.abs(q - start[arm]))) for arm, q in goals.items())
        if distance <= _SETTLE:
            return
        if distance > 90:
            raise RuntimeError("reviewed taught segment exceeds its joint travel envelope")
        time_s = max(0.75, 1.875 * distance / _MAX_SPEED, math.sqrt(6 * distance / _MAX_ACCEL))
        self._enable(start)
        begin = time.monotonic()
        while (now := time.monotonic()) - begin < time_s:
            t = (now - begin) / time_s
            f = t**3 * (10 + t * (-15 + t * 6))
            point = {arm: start[arm] + f * (q - start[arm]) for arm, q in goals.items()}
            self._send(point)
            self._tracking(point)
            time.sleep(max(0, _PERIOD - (time.monotonic() - now)))
        self._finish(goals)

    def move(self, arm, q):
        self._move({arm: q})

    def move_both(self, left, right):
        self._move({"left": left, "right": right})

    def _kine(self, arm):
        if arm not in self.kinematics:
            load = self.src.load_left_kine if arm == "left" else self.src.load_right_kine
            self.kinematics[arm] = load(self.src.default_sdk_root())
        return self.kinematics[arm]

    def flange(self, arm):
        return self.src.flange_from_joints(self._kine(arm), self.read(arm))

    def line(self, arm, pose, speed_mm_s=5.0, max_mm=45.0, ceiling_mm=80.0):
        kine = self._kine(arm)
        initial = self.read(arm)
        start = self.src.flange_from_joints(kine, initial)
        pose = np.asarray(pose, dtype=float)
        if (pose.shape != (4, 4) or not np.isfinite(pose).all() or not 0.2 <= speed_mm_s <= 8
                or type(max_mm) not in (int, float) or type(ceiling_mm) not in (int, float)
                or not 1 <= max_mm <= ceiling_mm <= 150):
            raise RuntimeError("invalid bounded Cartesian request")
        if np.linalg.norm(pose[:3, 3] - start[:3, 3]) > max_mm / 1000:
            raise RuntimeError(f"Cartesian installation primitive is longer than {max_mm:g} mm")
        if np.linalg.norm(pose - start) < 1e-6:
            return
        points, handle = kine.movLA(self.src.pose_xyzabc(kine, start), self.src.pose_xyzabc(kine, pose),
                                    initial.tolist(), vel=speed_mm_s, acc=12.0, freq_hz=50)
        if handle is None:
            raise RuntimeError("SDK could not produce a Cartesian trajectory")
        try:
            samples = [self._checked(arm, q) for q in points]
            if not samples or len(samples) > 1600:
                raise RuntimeError("invalid Cartesian trajectory length")
            for a, b in zip([initial, *samples[:-1]], samples, strict=True):
                if np.max(np.abs(a - b)) > 20 * _PERIOD:
                    raise RuntimeError("Cartesian trajectory exceeds joint speed")
            end_pose = self.src.flange_from_joints(kine, samples[-1])
            if (np.linalg.norm(end_pose[:3, 3] - pose[:3, 3]) > 0.0007
                    or np.linalg.norm(end_pose[:3, :3] - pose[:3, :3]) > 0.035):
                raise RuntimeError("Cartesian endpoint does not match the requested tool pose")
            self._enable({arm: initial})
            for q in samples:
                begin = time.monotonic()
                self._send({arm: q})
                self._tracking({arm: q})
                time.sleep(max(0, _PERIOD - (time.monotonic() - begin)))
            self._finish({arm: samples[-1]})
        finally:
            kine.destroy_point_set(handle)

    def _gripper(self):
        if self.gripper is None:
            self.gripper = self.src.RgdSerial(LEFT_GRIPPER, force=self.src.GRIP_FORCE, speed=50,
                                              rotate_force=self.src.GRIP_ROTATE_FORCE, rotate_speed=self.src.GRIP_ROTATE_SPEED)
        return self.gripper

    def grip_status(self):
        status = self._gripper().status()
        if status["fault"] or not status["active"]:
            raise RuntimeError("RGD is not initialized or reports a fault")
        return status

    def _grip_setting(self, name, default):
        src = getattr(self, "src", None)
        return getattr(src, name, default) if src is not None else default

    def _settle_grip(self, opening, rotation, timeout_s=15, tolerance_deg=50):
        # Same gate as play_left_arm_right: GRIP_ROTATION_TOL_DEG / GRIP_OPENING_TOL.
        opening_tol = float(self._grip_setting("GRIP_OPENING_TOL", 50))
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            state = self.grip_status()
            if (abs(state["position"] - opening) <= opening_tol
                    and (rotation is None or abs(state["rotation_deg"] - rotation) <= tolerance_deg)):
                return state
            # Keep re-issuing like command_gripper — do not stop mid-travel.
            device = self._gripper()
            if rotation is not None:
                device.set_absolute_rotation(int(rotation))
                device._grip_target = None
            device.set_opening(int(opening))
            time.sleep(0.05)
        raise RuntimeError("RGD did not report the requested position/rotation")

    def grip(self, opening, rotation=None):
        status = self.grip_status()
        device = self._gripper()
        delta = abs(float(status["rotation_deg"]) - float(rotation)) if rotation is not None else 0.0
        # Large taught swings (e.g. 902 → -1 at points 13/14) need time; no
        # short-path 8° settle that declares done early.
        rotate_speed = max(1.0, float(self._grip_setting("GRIP_ROTATE_SPEED", 50)))
        timeout_s = max(30.0, 15.0 + delta / rotate_speed * 1.5)
        tolerance_deg = float(self._grip_setting("GRIP_ROTATION_TOL_DEG", 50))
        try:
            if rotation is not None:
                device.set_absolute_rotation(int(rotation))
                device._grip_target = None
            device.set_opening(int(opening))
            return self._settle_grip(opening, rotation, timeout_s=timeout_s, tolerance_deg=tolerance_deg)
        except BaseException:
            device.stop()
            raise

    def spin_grip_relative(self, degrees, opening, feed_pose=None, speed_mm_s=0.5):
        if type(degrees) is not int or not 0 < degrees <= 720:
            raise RuntimeError("prethread turn count is outside its envelope")
        start = self.grip_status()["rotation_deg"]
        device = self._gripper()
        device.set_opening(int(opening))
        try:
            device.rotate_relative(degrees)
            if feed_pose is not None:
                self.line("left", feed_pose, speed_mm_s=speed_mm_s)
            status = self._settle_grip(opening, start + degrees)
            return {"measured_rotation_deg": status["rotation_deg"] - start,
                    "opening": status["position"]}
        finally:
            device.stop()

    def spin_feed_absolute(self, degrees, opening, feed_pose=None, speed_mm_s=0.5, pause_s=1.0):
        """Feed along the screw while turning to an absolute angle, then open.

        Matches the audited insertion: half rotation speed, absolute target,
        settle at the closed opening, then open and hold.
        """
        if type(degrees) is not int or not 0 < degrees <= 32767:
            raise RuntimeError("absolute screw rotation is outside the gripper range")
        device = self._gripper()
        saved = int(device.rotate_speed)
        half = max(1, saved // 2)
        try:
            device.set_rotate_speed(half)
            device.set_absolute_rotation(degrees)
            device.set_opening(int(opening))
            if feed_pose is not None:
                self.line("left", feed_pose, speed_mm_s=speed_mm_s)
            self._settle_grip(int(opening), degrees, timeout_s=150, tolerance_deg=50)
        except BaseException:
            device.stop()
            device.set_rotate_speed(saved)
            raise
        device.set_rotate_speed(saved)
        device.set_absolute_rotation(degrees)
        device.set_opening(1000)
        state = self._settle_grip(1000, degrees, timeout_s=30, tolerance_deg=50)
        time.sleep(float(pause_s))
        return {"measured_rotation_deg": state["rotation_deg"], "opening": state["position"],
                "absolute_rotation_deg": degrees, "rotate_speed": half}

    def tighten_drill(self):
        from xrobotoolkit_teleop.hardware.interface.rs00_drill import Rs00Drill

        drill = Rs00Drill("can1", 127, 5.0, telemetry=True)
        start = self.read("right")

        def spin(reverse, seconds):
            drill.forward = reverse
            drill._start()
            if not drill._running:
                raise RuntimeError("right drill did not start")
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline:
                if drill.torque_limited or not drill._running:
                    raise RuntimeError("right drill stopped or hit its torque protection")
                if np.max(np.abs(self.read("right") - start)) > _SETTLE:
                    raise RuntimeError("right arm drifted while tightening")
                time.sleep(0.04)
            drill.stop()

        try:
            drill.open()
            duration = min(float(self.src.DRILL_SPIN_SEC), 6.0)
            spin(False, duration)
            unwind = min(float(self.src.DRILL_UNWIND_SEC), 0.3)
            if unwind > 0:
                spin(True, unwind)
            return {"timed_spin_sec": duration, "timed_unwind_sec": unwind, "commanded_torque_nm": 5.0}
        finally:
            try:
                drill.stop()
            finally:
                drill.close()
