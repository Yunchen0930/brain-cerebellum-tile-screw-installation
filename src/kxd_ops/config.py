"""Station and process files. Arm and end-effector choice lives here."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)
    data = yaml.safe_load(file_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{file_path} must contain a mapping")
    return data


def station_limits(station: dict[str, Any]) -> dict[str, float]:
    safety = station.get("safety") or {}
    return {
        "max_nudge_mm": float(safety.get("max_nudge_mm", 5.0)),
        "max_joint_delta_deg": float(safety.get("max_joint_delta_deg", 20.0)),
        "max_torque_nm": float(safety.get("max_torque_nm", 14.0)),
        "max_rotate_deg": float(safety.get("max_rotate_deg", 720.0)),
        "max_speed_deg_s": float(safety.get("max_speed_deg_s", 20.0)),
        "command_timeout_s": float(safety.get("command_timeout_s", 30.0)),
    }
