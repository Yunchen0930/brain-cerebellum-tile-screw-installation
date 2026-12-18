"""Image judgment for installation. The model never emits motion parameters."""

from __future__ import annotations

import base64
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from typing import Any, Callable

PROMPTS = {
    "grasp": "检查左夹爪是否实际夹住一颗完整螺钉。confirmed=两爪之间可明确看见被夹持的螺钉；"
             "rejected=两爪清晰可见，而且空夹或螺钉脱落。工作台上的螺钉不算。",
    "left_seat": "检查夹持的螺钉尖端是否已经进入指定孔口。confirmed=接合有明确可见证据；"
                 "rejected=尖端清楚地在孔外或偏到孔边。仅对准、挡住孔口或碰到孔边不算入孔。",
    "right_seat": "检查钻头尖端是否进入目标螺钉的驱动槽并在视觉上同轴。"
                  "confirmed=入槽和对正有明确可见证据；rejected=能清楚看见未入槽或偏斜。",
    "alignment_view": "检查退出后的画面里目标孔/螺钉槽和工具末端是否都可辨认，"
                      "并能用于核对对位。confirmed=两个目标均可见；rejected=明确缺失。",
}
MAX_JPEG_BYTES = 1_500_000
MAX_AXIS_ERROR_DEG = 2.0
MAX_LATERAL_ERROR_MM = 1.0
MAX_ADJUSTMENT_MM = 2.0
MAX_ADJUSTMENT_DEG = 2.0


def decode_jpeg(value: object) -> bytes | None:
    if not isinstance(value, str) or len(value) > 2_000_000:
        return None
    try:
        jpeg = base64.b64decode(value, validate=True)
    except ValueError:
        return None
    if 4 < len(jpeg) <= MAX_JPEG_BYTES and jpeg.startswith(b"\xff\xd8") and jpeg.endswith(b"\xff\xd9"):
        return jpeg
    return None


def judge(
    brain,
    mode: str,
    prompt: str,
    evidence: dict,
    jpeg_b64: object,
    *,
    on_event: Callable[[str, dict[str, Any]], None] | None = None,
    stage_id: str = "",
) -> str:
    def emit(kind: str, payload: dict[str, Any]) -> None:
        if on_event is not None:
            on_event(kind, payload)

    if mode == "simulate":
        value = evidence.get("simulation_verdict")
        verdict = value if value in ("confirmed", "rejected") else "unknown"
        emit("brain_vlm_result", {
            "stage_id": stage_id, "prompt": prompt, "model": "simulate",
            "verdict": verdict, "confidence": 1.0 if verdict != "unknown" else 0.0,
            "reason": "仿真固定结果", "elapsed_s": 0.0,
        })
        return verdict
    jpeg = decode_jpeg(jpeg_b64)
    if brain is None or jpeg is None:
        emit("brain_vlm_result", {
            "stage_id": stage_id, "prompt": prompt, "model": getattr(brain, "model", "none"),
            "verdict": "unknown", "confidence": 0.0,
            "reason": "缺少视觉模型客户端" if brain is None else "缺少有效图像", "elapsed_s": 0.0,
        })
        return "unknown"
    model = str(getattr(brain, "model", "") or type(brain).__name__)
    emit("brain_vlm_call", {
        "stage_id": stage_id, "prompt": prompt, "model": model, "image_bytes": len(jpeg),
    })
    started = time.monotonic()
    try:
        with TemporaryDirectory(prefix="kxd-install-image-") as directory:
            path = Path(directory) / "frame.jpg"
            path.write_bytes(jpeg)
            reply = brain.complete(
                "install_vision", PROMPTS[prompt] + " 看不清、被遮挡或证据不足一律 unknown。"
                '只输出 JSON：{"verdict":"confirmed|rejected|unknown","confidence":0.0,"reason":"一句简短判断依据"}。',
                [str(path)], {},
            )
    except Exception as exc:
        # A malformed frame, model error or network outage never authorizes motion.
        emit("brain_vlm_result", {
            "stage_id": stage_id, "prompt": prompt, "model": model,
            "verdict": "unknown", "confidence": 0.0,
            "reason": f"模型调用异常：{exc}", "elapsed_s": time.monotonic() - started,
        })
        return "unknown"
    elapsed = time.monotonic() - started
    if not isinstance(reply, dict):
        emit("brain_vlm_result", {
            "stage_id": stage_id, "prompt": prompt, "model": model,
            "verdict": "unknown", "confidence": 0.0,
            "reason": "模型返回非 JSON 对象", "elapsed_s": elapsed,
        })
        return "unknown"
    raw_verdict = reply.get("verdict")
    confidence = reply.get("confidence")
    reason = str(reply.get("reason") or "")
    if raw_verdict not in ("confirmed", "rejected") or not in_range(confidence, 1.0, minimum=0.8):
        note = reason or (f"置信度不足({confidence})" if raw_verdict in ("confirmed", "rejected") else f"原始结论={raw_verdict}")
        emit("brain_vlm_result", {
            "stage_id": stage_id, "prompt": prompt, "model": model,
            "verdict": "unknown", "confidence": confidence,
            "reason": note, "elapsed_s": elapsed,
        })
        return "unknown"
    emit("brain_vlm_result", {
        "stage_id": stage_id, "prompt": prompt, "model": model,
        "verdict": raw_verdict, "confidence": confidence,
        "reason": reason, "elapsed_s": elapsed,
    })
    return raw_verdict


def in_range(value: object, maximum: float, *, minimum: float = 0.0) -> bool:
    return type(value) in (float, int) and minimum <= value <= maximum


def vector(value: object) -> tuple[float, ...] | None:
    if not isinstance(value, (tuple, list)) or len(value) != 3:
        return None
    if not all(in_range(x, 100_000.0, minimum=-100_000.0) for x in value):
        return None
    return tuple(value)


def unit(value: object) -> tuple[float, ...] | None:
    v = vector(value)
    if v is None or (length := math.hypot(*v)) < 1e-8:
        return None
    return tuple(x / length for x in v)


def axis_errors(evidence: dict) -> tuple[float, float] | None:
    """Measure angle and lateral tip error in one calibrated robot base frame."""
    data = evidence.get("geometry")
    if evidence.get("calibrated_geometry") is not True or not isinstance(data, dict):
        return None
    target_axis = unit(data.get("target_axis_inward_base"))
    tool_axis = unit(data.get("tool_axis_inward_base"))
    target = vector(data.get("target_point_base_mm"))
    tip = vector(data.get("tip_point_base_mm"))
    if None in (target_axis, tool_axis, target, tip):
        return None
    cosine = sum(a * b for a, b in zip(target_axis, tool_axis))
    angle = math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
    between = tuple(a - b for a, b in zip(tip, target))
    along = sum(a * b for a, b in zip(between, target_axis))
    lateral = math.hypot(*(a - along * b for a, b in zip(between, target_axis)))
    return angle, lateral


def coaxial(evidence: dict) -> bool:
    errors = axis_errors(evidence)
    return errors is not None and errors[0] <= MAX_AXIS_ERROR_DEG and errors[1] <= MAX_LATERAL_ERROR_MM


def axial_exit(evidence: dict) -> bool:
    data = evidence.get("geometry")
    if evidence.get("calibrated_geometry") is not True or not isinstance(data, dict):
        return False
    # Undo the last verified insertion axis, not a model-generated direction.
    inward = unit(data.get("feed_axis_inward_base"))
    exit_direction = unit(data.get("retract_delta_base_mm"))
    return (
        inward is not None and exit_direction is not None
        and sum(a * b for a, b in zip(inward, exit_direction)) <= -math.cos(math.radians(1.0))
        and evidence.get("retract_holds_orientation") is True
    )


def bounded_alignment(evidence: dict) -> bool:
    return (
        evidence.get("calibrated_geometry") is True
        and evidence.get("within_nominal_envelope") is True
        and in_range(evidence.get("adjustment_mm"), MAX_ADJUSTMENT_MM)
        and in_range(evidence.get("adjustment_deg"), MAX_ADJUSTMENT_DEG)
    )
