"""Stationary wrist perception over the legacy ROS String topics; no motion I/O."""

from __future__ import annotations

import base64
from contextlib import contextmanager, ExitStack
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
import time


_DEPLOY = Path("/home/ubuntu/ganzhi/kexuedao_deploy_20261111")
RESULT_DIR = _DEPLOY / "data/result_images"
_DDS_PROFILE = _DEPLOY / "orin_kexuedao_offline_20261027/app/kexuedao/config/fastrtps_udp_only.xml"
_REPLY_MODES = {
    ("left", "workbench"): ("workbench", "screws", "holes"),
    ("left", "tile_pair"): ("tile_pair",),
    ("left", "grasp"): ("grasp",),
    ("left", "align"): ("align",),
    ("right", "holes"): ("holes",),
}
_CONTACT_MODE = {"left": "tile_pair", "right": "holes"}
# Discovery plus result must fit the broker's non-motion inspect deadline (~52 s).
# play_left_arm_right waits up to 20 s to subscribe + 30 s for the result.
_DISCOVERY_SEC = 4.0
_RESPONSE_SEC = 45.0
_STAMP_SKEW_S = 2.0
_BUSY_BACKOFF_S = 0.4
_POLL_SEC = 0.1
_MAX_REPLY_CHARS = 1_000_000
MAX_JPEG_BYTES = 1_500_000  # The install vision consumer allows 2,000,000 base64 characters.
_MAX_PIXELS = 16_777_216
_SCAN_MARKER = re.compile(rb"(?<!\xff)\xff+(?=[^\xff\x00\xd0-\xd7])")


class PerceptionError(RuntimeError):
    """The camera did not supply the requested fresh result or required image."""


@contextmanager
def _ros_client(trigger_topic, result_topic, receive):
    import rclpy
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from std_msgs.msg import String

    if _DDS_PROFILE.is_file():
        os.environ.setdefault("FASTRTPS_DEFAULT_PROFILES_FILE", str(_DDS_PROFILE))

    with ExitStack() as stack:
        context = Context()
        rclpy.init(context=context)
        stack.callback(context.try_shutdown)
        node = Node("kxd_install_right_perception", context=context)
        stack.callback(node.destroy_node)
        executor = SingleThreadedExecutor(context=context)
        stack.callback(executor.shutdown, timeout_sec=0.5)
        executor.add_node(node)
        # Use matched endpoints for both directions before sending the trigger.
        node.create_subscription(String, result_topic, lambda msg: receive(msg.data), 10)
        publisher = node.create_publisher(String, trigger_topic, 10)

        def matched():
            # Humble's Subscription has no get_publisher_count. These node queries are the graph API used by the legacy scripts.
            return node.count_subscribers(trigger_topic) > 0 and node.count_publishers(result_topic) > 0

        yield (
            lambda mode: publisher.publish(String(data=mode)),
            matched,
            executor.spin_once,
        )


def capture(arm, mode, *, trigger=None, client=None) -> dict:
    """Return one fresh, unmodified result, including detector ``ok: false``.

    Supported requests: left/workbench, left/tile_pair, left/grasp, right/holes.
    No motion is commanded or measured; the caller owns the stationary pose.
    Raises ValueError for unsupported requests, PerceptionError for timeouts.
    The topic protocol has no request ID; callers must serialize same-camera
    requests and avoid triggering that camera from another client concurrently.
    An injected ``client(trigger_topic, result_topic, receive)`` is a context
    manager yielding ``(publish_mode, is_ready, spin_once)`` callables.
    """
    expected = _REPLY_MODES.get((arm, mode)) if isinstance(arm, str) and isinstance(mode, str) else None
    if expected is None:
        raise ValueError(f"unsupported wrist perception request: {arm!r}/{mode!r}")

    prefix = f"/kexuedao/{arm}_arm/image_perception"
    requested_at = deadline = result = None
    request_id = None
    busy = False

    def receive(data):
        nonlocal result, busy
        if (requested_at is None or result is not None or time.monotonic() >= deadline
                or not isinstance(data, str) or len(data) > _MAX_REPLY_CHARS):
            return
        received_at = time.time()
        try:
            payload = json.loads(data)
        except (ValueError, TypeError, RecursionError):
            return
        if not isinstance(payload, dict) or payload.get("mode") not in expected:
            return
        if request_id is not None and str(payload.get("request_id") or "") != str(request_id):
            return
        if str(payload.get("error") or "").startswith("busy"):
            busy = True
            return
        # Match play_left_arm_right.perception_reply_status: mode + request_id are
        # enough. stamp_sec is optional; when present allow a small capture skew
        # before the trigger wall time so grasp/tile replies are not dropped.
        stamp = payload.get("stamp_sec")
        if type(stamp) in (float, int) and math.isfinite(float(stamp)):
            stamp = float(stamp)
            if not (requested_at - _STAMP_SKEW_S <= stamp <= received_at + 1.0):
                return
        elif stamp is not None:
            return
        result = payload

    factory = _ros_client if client is None else client
    with factory(prefix + "/trigger", prefix + "/result", receive) as (publish, ready, spin):
        discovery = time.monotonic() + _DISCOVERY_SEC
        while True:
            remaining = discovery - time.monotonic()
            if remaining <= 0:
                raise PerceptionError(f"{arm} wrist perception topics did not connect")
            if ready():
                break
            spin(min(_POLL_SEC, remaining))

        published = mode if trigger is None else trigger
        if trigger is not None:
            try:
                request_id = json.loads(trigger).get("request_id")
            except (ValueError, TypeError, AttributeError):
                request_id = None
        deadline = time.monotonic() + (48.0 if mode == "align" else _RESPONSE_SEC)
        requested_at = time.time()
        publish(published)
        while result is None:
            if busy:
                # tile_pair/grasp may return busy without a request_id; keep the pose
                # and ask again so operator rescan does not abort the whole install.
                busy = False
                pause = time.monotonic() + _BUSY_BACKOFF_S
                while result is None and time.monotonic() < min(pause, deadline):
                    spin(min(_POLL_SEC, max(0.0, min(pause, deadline) - time.monotonic())))
                if result is not None:
                    break
                if time.monotonic() >= deadline:
                    raise PerceptionError(f"{arm} wrist did not return a fresh {mode} result")
                requested_at = time.time()
                publish(published)
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise PerceptionError(f"{arm} wrist did not return a fresh {mode} result")
            spin(min(_POLL_SEC, remaining))
    return result


def _valid_jpeg(data: bytes) -> bool:
    """Check JPEG marker structure and bound dimensions without a decoder."""
    if not (4 < len(data) <= MAX_JPEG_BYTES and data.startswith(b"\xff\xd8")
            and data.endswith(b"\xff\xd9")):
        return False
    pos = 2
    components = 0
    saw_scan = False
    while pos < len(data):
        if data[pos] != 0xff:
            return False
        while pos < len(data) and data[pos] == 0xff:
            pos += 1
        if pos == len(data):
            return False
        marker = data[pos]
        pos += 1
        if marker == 0xd9:
            return saw_scan and pos == len(data)
        if marker in (0x00, 0x01) or 0xd0 <= marker <= 0xd8 or pos + 2 > len(data):
            return False
        size = int.from_bytes(data[pos:pos + 2], "big")
        end = pos + size
        if size < 2 or end > len(data):
            return False
        if marker in (0xc0, 0xc1, 0xc2):  # Baseline/extended sequential/progressive DCT
            if components or size < 11:
                return False
            height = int.from_bytes(data[pos + 3:pos + 5], "big")
            width = int.from_bytes(data[pos + 5:pos + 7], "big")
            components = data[pos + 7]
            if not (0 < height * width <= _MAX_PIXELS and 1 <= components <= 4
                    and size == 8 + 3 * components):
                return False
        if marker == 0xda:
            if size < 8 or not 1 <= data[pos + 2] <= components or size != 6 + 2 * data[pos + 2]:
                return False
            match = _SCAN_MARKER.search(data, end)
            if match is None or match.start() == end:
                return False
            saw_scan = True
            end = match.start()
        pos = end
    return False


def _result_jpeg(payload: dict) -> bytes | None:
    raw = payload.get("result_image")
    if not isinstance(raw, str) or not raw or "\0" in raw:
        return None
    advertised = PurePosixPath(raw)
    if ".." in advertised.parts or advertised.suffix.lower() not in (".jpg", ".jpeg"):
        return None
    # The publisher names a container file. Only its basename is meaningful
    # against the host mount; never open the publisher's path as a host path.
    try:
        with ExitStack() as stack:
            root = os.open(RESULT_DIR, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            stack.callback(os.close, root)
            fd = os.open(advertised.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=root)
            stack.callback(os.close, fd)
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or not 4 < info.st_size <= MAX_JPEG_BYTES:
                return None
            with os.fdopen(fd, "rb", closefd=False) as stream:
                data = stream.read(MAX_JPEG_BYTES + 1)
    except OSError:
        return None
    return data if _valid_jpeg(data) else None


def image_b64(payload: dict) -> str | None:
    """Return plain ASCII base64 for the bounded result JPEG, or None."""
    data = _result_jpeg(payload)
    return base64.b64encode(data).decode("ascii") if data is not None else None


def contact_b64(arm, *, client=None) -> str:
    """Capture a left tile_pair or right holes view; raise if no JPEG exists.

    An image alone does not establish contact, target identity, or geometry.
    """
    if not isinstance(arm, str) or arm not in _CONTACT_MODE:
        raise ValueError(f"unsupported wrist: {arm!r}")
    frame = image_b64(capture(arm, _CONTACT_MODE[arm], client=client))
    if frame is None:
        raise PerceptionError(f"{arm} wrist result did not contain a usable contact JPEG")
    return frame


def annotated_b64(payload: dict, numbered) -> str | None:
    """Draw legacy ``(choice, tile, center)`` triples on a left tile_pair JPEG.

    Return None if a numbered JPEG cannot be produced, including when OpenCV
    is unavailable. Use image_b64 for the original unnumbered view.
    """
    if payload.get("mode") != "tile_pair" or (data := _result_jpeg(payload)) is None:
        return None
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None
    try:
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8),
                            cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if image is None:
            return None
        height, width = image.shape[:2]
        drawn = False
        for choice, _tile, center in numbered:
            if center is None:
                continue
            try:
                x, y = map(float, center)
            except (TypeError, ValueError, OverflowError):
                continue
            if not (math.isfinite(x) and math.isfinite(y)):
                continue
            u, v = round(x), round(y)
            if not (0 <= u < width and 0 <= v < height):
                continue
            cv2.circle(image, (u, v), 28, (0, 255, 255), -1)
            cv2.putText(image, str(choice), (max(0, u - 12), min(height - 1, v + 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 3, cv2.LINE_AA)
            drawn = True
        if drawn:
            ok, encoded = cv2.imencode(".jpg", image)
            if ok and encoded.nbytes <= MAX_JPEG_BYTES:
                output = encoded.tobytes()
                if _valid_jpeg(output):
                    return base64.b64encode(output).decode("ascii")
    except cv2.error:
        return None
    return None
