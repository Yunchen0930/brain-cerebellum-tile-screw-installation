#!/usr/bin/env python3
"""Extract taught waypoints from robot source without importing or running it."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
UNSCREW = "grasp_drill.py"
INSTALL = "play_left_arm.py"
INSTALL_RIGHT = "play_left_arm_right.py"


def load_assignments(path):
    source = path.read_bytes()
    expressions = {}
    for node in ast.parse(source, filename=str(path)).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    expressions[target.id] = node.value
    return expressions, hashlib.sha256(source).hexdigest()


def literal(expressions, name):
    expr = expressions[name]
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute):
        if isinstance(expr.func.value, ast.Name) and expr.func.value.id == "np" and expr.func.attr == "array":
            expr = expr.args[0]
    return ast.literal_eval(expr)


def joint_rows(value):
    if not value or any(len(row) != 7 or any(not math.isfinite(number) for number in row) for row in value):
        raise ValueError("expected finite seven-axis taught positions")
    return value


def build_profile(directory: Path) -> dict:
    unscrew, unscrew_hash = load_assignments(directory / UNSCREW)
    install, install_hash = load_assignments(directory / INSTALL)
    u = lambda name: literal(unscrew, name)
    i = lambda name: literal(install, name)
    coarse = joint_rows(u("COARSE_RIGHT_DEG"))
    left_positions = joint_rows(i("LEFT_SOLO_DEG"))
    left_grip = i("LEFT_SOLO_GRIP")
    first, last = i("START_INDEX"), i("END_INDEX")
    if len(left_positions) != len(left_grip) or not 1 <= first <= last <= len(left_positions):
        raise ValueError("install index / gripping table mismatch")
    return {
        "version": 1,
        "source_sha256": {UNSCREW: unscrew_hash, INSTALL: install_hash},
        "unscrew": {
            "right_approach_deg": coarse[:u("UPPER_APPROACH_INDEX") + 1],
            "right_return_deg": coarse[u("LOWER_INSERT_INDEX") + 1:],
            "head_view_point": u("HEAD_LOOK_POINT"),
            "wrist_view_point": u("WRIST_LOOK_POINT"),
            "upper_face_deg": joint_rows([u("UPPER_STANDOFF_DEG")])[0],
            "lower_face_deg": joint_rows([u("LOWER_STANDOFF_DEG")])[0],
            "upper_retreat_deg": joint_rows(u("UPPER_RETREAT_DEG")),
            "edge_upper_face_deg": joint_rows([u("LAST_UPPER_FACE_DEG")])[0],
            "edge_lower_face_deg": joint_rows([u("LAST_LOWER_FACE_DEG")])[0],
            "edge_upper_retreat_deg": joint_rows(u("LAST_UPPER_RETREAT_DEG")),
            "edge_lower_retreat_deg": joint_rows([u("LAST_LOWER_RETREAT_DEG")])[0],
            "left_carry_deg": joint_rows(u("LEFT_CARRY_DEG")),
            "left_return_deg": joint_rows(u("LEFT_RETURN_DEG")),
            "left_close_at": u("LEFT_CLOSE_AT"),
            "left_open_at": u("LEFT_OPEN_AT"),
            "left_retract_delay_s": u("LEFT_RETRACT_DELAY_SEC"),
            "left_install_from_unscrew_deg": joint_rows(u("LEFT_INSTALL_DEG")),
        },
        "install": {
            "enabled_points": list(range(first, last + 1)),
            "disabled_prefix_points": list(range(1, first)),
            "left_taught_deg": left_positions,
            "left_grip_abs_deg_opening": left_grip,
            "right_observe_point": i("RIGHT_RETURN_INDEX"),
            "right_observe_deg": joint_rows([i("RIGHT_RETURN_DEG")])[0],
            "upper_pick_id": i("SIDE_LEFT_INDEX"),
            "lower_pick_id": i("LEFT_INDEX"),
            "legacy_absolute_spin_deg": i("TILE_SPIN_DEG"),
            "legacy_feed_mm": 1_000 * i("INSERT_SPIN_FEED_M"),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install-right", action="store_true", help="audit the right-arm installation variant")
    parser.add_argument("--source-dir", type=Path, default=ROOT / "robot-source")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.install_right:
        profile = build_install_right_profile(args.source_dir)
        default = "install_right_profile.json"
    else:
        profile = build_profile(args.source_dir)
        default = "tile_source_profile.json"
    output = args.output or ROOT / "robot-source" / default
    output.write_text(json.dumps(profile, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(output)


def build_install_right_profile(directory: Path) -> dict:
    expressions, digest = load_assignments(directory / INSTALL_RIGHT)

    def read(name):
        return literal(expressions, name)

    first, last = read("SCREW_LOOK_INDEX"), read("END_INDEX")
    upper_lift, upper_look = read("SCREW4_LIFT_INDEX"), read("TILE_LOOK_INDEX")
    upper_rows = joint_rows(read("SCREW4_DEG"))
    lower_lift_mm = read("SCREW1_LIFT_M") * 1000
    upper_lift_mm = read("SCREW4_POST_GRASP_LIFT_M") * 1000
    right_return = read("RIGHT_RETURN_INDEX")
    if ((first, last, right_return) != (23, 26, 26)
            or (read("SIDE_LEFT_INDEX"), read("LEFT_INDEX")) != (4, 1)
            or (upper_lift_mm, lower_lift_mm) != (40, 40)
            or not 1 < upper_lift < upper_look < len(upper_rows) - 1):
        raise ValueError("the reviewed source checkpoints changed")
    points = joint_rows(read("LEFT_SOLO_DEG"))
    grips = read("LEFT_SOLO_GRIP")
    if len(points) != len(grips) or len(points) < last:
        raise ValueError("taught point table does not cover the reviewed range")
    return {
        "source": INSTALL_RIGHT, "source_sha256": digest, "start_point": first,
        "numbered_points": {str(n): {"left_deg": points[n - 1], "left_grip": grips[n - 1],
                                     "right_deg": read("RIGHT_RETURN_DEG") if n == right_return else None}
                            for n in range(first, last + 1)},
        "upper_screw": {"screw": 4, "through_pre_lift_deg": upper_rows[:upper_lift],
                        "lift_mm": upper_lift_mm,
                        "after_lift_to_look_deg": upper_rows[upper_lift + 1:upper_look + 1],
                        "face_seed_deg": upper_rows[-1]},
        "lower_screw": {"screw": 1, "approach_deg": read("SCREW1_APPROACH_DEG"),
                        "grasp_seed_deg": read("SCREW1_GRASP_DEG"),
                        "post_grasp_deg": joint_rows(read("SCREW1_POST_GRASP_DEG")),
                        "lift_mm": lower_lift_mm, "face_seed_deg": read("LEFT_LOWER_FACE_DEG")},
        "legacy": {"left_absolute_spin_deg": read("TILE_SPIN_DEG"),
                   "left_spin_feed_mm": read("INSERT_SPIN_FEED_M") * 1000,
                   "right_upper_outside_mm": read("UPPER_DRILL_OUTSIDE_M") * 1000,
                   "right_lower_outside_mm": read("DRILL_OUTSIDE_M") * 1000,
                   "right_spin_feed_mm": read("DRILL_SPIN_FEED_M") * 1000},
    }


if __name__ == "__main__":
    main()
