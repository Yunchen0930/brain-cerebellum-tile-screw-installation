#!/usr/bin/env python3
"""Verify deployed source and ROS graph on the robot. Never opens a motion device."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time


CAMERAS = ("left_arm", "right_arm", "head")
DDS_PROFILE = Path(
    "/home/ubuntu/ganzhi/kexuedao_deploy_20261111/"
    "orin_kexuedao_offline_20261027/app/kexuedao/config/fastrtps_udp_only.xml"
)


def start_ros():
    if DDS_PROFILE.is_file():
        os.environ.setdefault("FASTRTPS_DEFAULT_PROFILES_FILE", str(DDS_PROFILE))
    import rclpy

    rclpy.init()
    return rclpy


def describe(robot_repo: Path, profile_path: Path) -> dict:
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    changed = []
    for name in ("grasp_drill.py", "play_left_arm.py"):
        source = robot_repo / "scripts" / "hardware" / name
        if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != profile["source_sha256"][name]:
            changed.append(name)
    if changed:
        return {"ok": False, "status": "source_changed", "message": "现场源码已变化：" + ", ".join(changed)}
    return {
        "ok": True,
        "status": "audit_only",
        "stages": {},
        "source_sha256": profile["source_sha256"],
        "enabled_install_points": profile["install"]["enabled_points"],
        "tray_return_points": len(profile["unscrew"]["left_return_deg"]),
        "blockers": [
            "安装脚本实际跳过第 1–20 点；抓取、搬运及放置新瓦片的独立段尚未现场验证",
            "原预拧把旋转和进给合并；需要能区分持钉、未入孔、已入孔以及空转的独立现场证据",
            "示教数据已提取，但尚未绑定为带现场验证的单段运动驱动",
        ],
    }


def vision_graph() -> dict:
    rclpy = start_ros()
    node = rclpy.create_node("kxd_tile_graph_check")
    try:
        routes = {}
        deadline = time.monotonic() + 5.0
        while True:
            for camera in CAMERAS:
                root = f"/kexuedao/{camera}/image_perception"
                routes[camera] = {
                    "trigger_subscribers": node.count_subscribers(root + "/trigger"),
                    "result_publishers": node.count_publishers(root + "/result"),
                }
            if all(all(counts.values()) for counts in routes.values()) or time.monotonic() >= deadline:
                break
            rclpy.spin_once(node, timeout_sec=0.25)
        return {"ok": all(all(counts.values()) for counts in routes.values()), "routes": routes}
    finally:
        node.destroy_node()
        rclpy.shutdown()


def sample_left(mode: str) -> dict:
    """Request a real perception result; detection is not proof of seating."""
    rclpy = start_ros()
    from std_msgs.msg import String

    node = rclpy.create_node("kxd_tile_left_sample")
    try:
        root = "/kexuedao/left_arm/image_perception"
        publisher = node.create_publisher(String, root + "/trigger", 10)
        expected = {"workbench", "screws", "holes"} if mode == "workbench" else {mode}
        received = {}
        requested_at = None

        def save(message):
            if requested_at is None:
                return
            try:
                payload = json.loads(message.data)
            except ValueError:
                return
            if isinstance(payload, dict) and payload.get("mode") in expected:
                stamp = payload.get("stamp_sec")
                if type(stamp) not in (int, float) or stamp >= requested_at:
                    received["payload"] = payload

        node.create_subscription(String, root + "/result", save, 10)
        deadline = time.monotonic() + 6
        while time.monotonic() < deadline and (
            publisher.get_subscription_count() == 0 or node.count_publishers(root + "/result") == 0
        ):
            rclpy.spin_once(node, timeout_sec=0.1)
        if publisher.get_subscription_count() == 0:
            return {"ok": False, "status": "vision_offline"}
        requested_at = time.time()
        publisher.publish(String(data=mode))
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and not received:
            rclpy.spin_once(node, timeout_sec=0.15)
        if not received:
            return {"ok": False, "status": "vision_result_missing", "mode": mode}
        payload = received["payload"]
        return {
            "ok": payload.get("ok") is True,
            "mode": payload.get("mode"),
            "stamp_sec": payload.get("stamp_sec"),
            "result_image": payload.get("result_image"),
            "payload_keys": sorted(payload),
            "items": [
                {"id": item.get("id"), "fields": sorted(item)}
                for item in payload.get("items") or [] if isinstance(item, dict)
            ],
            "error": payload.get("error"),
        }
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--request", help="broker request; only describe is implemented")
    mode.add_argument("--vision", action="store_true", help="check the three ROS vision topic pairs")
    mode.add_argument("--sample-left", choices=("workbench", "tile_pair", "grasp"), help="trigger only left camera detection")
    parser.add_argument("--robot-repo", type=Path, default=Path.cwd())
    parser.add_argument("--profile", type=Path, default=Path(__file__).with_name("tile_source_profile.json"))
    args = parser.parse_args()
    try:
        if args.vision:
            result = vision_graph()
        elif args.sample_left:
            result = sample_left(args.sample_left)
        elif json.loads(args.request).get("operation") == "describe":
            result = describe(args.robot_repo, args.profile)
        else:
            result = {"ok": False, "status": "unbound", "message": "read-only station probe"}
    except (OSError, ValueError, ImportError) as exc:
        result = {"ok": False, "status": "probe_failed", "message": str(exc)}
    print(("KXD_STAGE " if args.request else "") + json.dumps(result, ensure_ascii=False))
    return 0 if args.request or result["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
