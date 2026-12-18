import base64
from contextlib import contextmanager
import importlib.util
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


MODULE = Path(__file__).resolve().parents[1] / "remote/install_right_perception.py"
spec = importlib.util.spec_from_file_location("install_right_perception", MODULE)
perception = importlib.util.module_from_spec(spec)
spec.loader.exec_module(perception)


class Camera:
    def __init__(self, monkeypatch, *, connected=True, replies=()):
        self.now = 0.0
        self.connected = connected
        self.replies = iter(replies)
        self.events = []
        monkeypatch.setattr(perception, "time", SimpleNamespace(
            monotonic=lambda: self.now, time=lambda: 1_000 + self.now,
        ))

    @contextmanager
    def client(self, trigger, result, receive):
        self.events.append((trigger, result))
        # A queued message before publishing must not satisfy the request.
        receive('{"mode":"grasp","stamp_sec":1000,"ok":true}')

        def publish(mode):
            self.events.append(mode)

        def spin(duration):
            assert 0 < duration <= 0.1
            self.now += duration
            response = next(self.replies, None)
            if response is not None:
                receive(response)

        try:
            yield publish, lambda: self.connected, spin
        finally:
            self.events.append("closed")


@pytest.mark.parametrize(("arm", "mode", "reply_mode"), [
    ("left", "workbench", "screws"),
    ("left", "workbench", "holes"),
    ("left", "tile_pair", "tile_pair"),
    ("right", "holes", "holes"),
    ("left", "grasp", "grasp"),
])
def test_routes_and_ignores_invalid_results(monkeypatch, arm, mode, reply_mode):
    proper = {"mode": reply_mode, "stamp_sec": 1000.01, "ok": False, "result_image": "view.jpg"}
    rejected = [json.dumps({"mode": reply_mode, "ok": True, **extra}) for extra in (
        {"stamp_sec": "1000"}, {"stamp_sec": True}, {"stamp_sec": 997.0},
        {"stamp_sec": float("inf")}, {"stamp_sec": float("nan")}, {"stamp_sec": 1100},
        {"stamp_sec": 1000.01, "mode": ["wrong"]}, {"stamp_sec": 1000.01, "mode": "wrong"},
    )]
    client = Camera(monkeypatch, replies=["[1]", "{", *rejected, json.dumps(proper)])
    assert perception.capture(arm, mode, client=client.client) == proper
    prefix = f"/kexuedao/{arm}_arm/image_perception"
    assert client.events == [(prefix + "/trigger", prefix + "/result"), mode, "closed"]


def test_grasp_accepts_reply_without_stamp_like_legacy_script(monkeypatch):
    # play_left_arm_right.perception_reply_status never requires stamp_sec.
    proper = {"mode": "grasp", "ok": True, "grasp": {"held": True, "score": 0.9}}
    client = Camera(monkeypatch, replies=[json.dumps(proper)])
    assert perception.capture("left", "grasp", client=client.client) == proper


def test_grasp_accepts_stamp_slightly_before_trigger(monkeypatch):
    proper = {"mode": "grasp", "stamp_sec": 999.5, "ok": True, "grasp": {"held": False}}
    client = Camera(monkeypatch, replies=[json.dumps(proper)])
    assert perception.capture("left", "grasp", client=client.client) == proper


def test_align_publishes_the_hole_label_and_waits_longer(monkeypatch):
    reply = {"mode": "align", "stamp_sec": 1000.01, "ok": True, "stable": True, "hole": "lower"}
    client = Camera(monkeypatch, replies=[json.dumps(reply)])
    trigger = '{"mode":"align","hole":"lower"}'
    assert perception.capture("left", "align", trigger=trigger, client=client.client) == reply
    assert client.events[1] == trigger

    client = Camera(monkeypatch)
    with pytest.raises(perception.PerceptionError, match="fresh align"):
        perception.capture("left", "align", trigger=trigger, client=client.client)
    assert client.now == pytest.approx(48)


def test_discovery_and_response_are_bounded(monkeypatch):
    client = Camera(monkeypatch, connected=False)
    with pytest.raises(perception.PerceptionError, match="did not connect"):
        perception.capture("right", "holes", client=client.client)
    assert len(client.events) == 2  # No trigger without discovery.
    assert client.now == pytest.approx(4)

    client = Camera(monkeypatch)
    with pytest.raises(perception.PerceptionError, match="fresh"):
        perception.capture("left", "grasp", client=client.client)
    assert client.events[1:] == ["grasp", "closed"]
    assert client.now == pytest.approx(45)

    busy = {"mode": "tile_pair", "stamp_sec": 1000.01, "ok": False, "error": "busy: running"}
    fresh = {"mode": "tile_pair", "stamp_sec": 1000.6, "ok": True, "result_image": "view.jpg"}
    client = Camera(monkeypatch, replies=[json.dumps(busy), None, None, None, None, json.dumps(fresh)])
    assert perception.capture("left", "tile_pair", client=client.client) == fresh
    assert client.events[1:] == ["tile_pair", "tile_pair", "closed"]

    with pytest.raises(ValueError, match="unsupported"):
        perception.capture("right", "tile_pair", client=client.client)


@pytest.fixture
def jpeg(monkeypatch, tmp_path):
    image = pytest.importorskip("PIL.Image")
    output = BytesIO()
    image.new("RGB", (128, 128), (12, 20, 35)).save(output, "JPEG", progressive=True)
    mount = tmp_path / "mount"
    mount.mkdir()
    data = output.getvalue()
    (mount / "view.jpg").write_bytes(data)
    monkeypatch.setattr(perception, "RESULT_DIR", mount)
    return mount, data


def test_only_bounded_jpegs_from_result_mount(jpeg, tmp_path):
    mount, data = jpeg
    assert base64.b64decode(perception.image_b64({"result_image": "/container/data/view.jpg"})) == data

    outside = tmp_path / "outside.jpg"
    outside.write_bytes(data)
    (mount / "link.jpg").symlink_to(outside)
    (mount / "dir.jpg").mkdir()
    os.mkfifo(mount / "pipe.jpg")
    (mount / "broken.jpg").write_bytes(b"\xff\xd8not-a-jpeg\xff\xd9")
    (mount / "truncated.jpg").write_bytes(data[:-2])
    (mount / "large.jpg").write_bytes(data + b"\x00" * perception.MAX_JPEG_BYTES)
    for path in (outside, "link.jpg", "dir.jpg", "pipe.jpg", "broken.jpg", "truncated.jpg",
                 "large.jpg", "/container/data/../view.jpg", "no.jpg", ""):
        assert perception.image_b64({"result_image": str(path)}) is None


@pytest.mark.parametrize(("arm", "mode"), [("left", "tile_pair"), ("right", "holes")])
def test_contact_requires_real_image_but_not_successful_detection(monkeypatch, jpeg, arm, mode):
    _, data = jpeg
    reply = {"mode": mode, "stamp_sec": 1000.01, "ok": False, "result_image": "view.jpg"}
    client = Camera(monkeypatch, replies=[json.dumps(reply)])
    assert base64.b64decode(perception.contact_b64(arm, client=client.client)) == data
    assert client.events[1] == mode

    client = Camera(monkeypatch, replies=[json.dumps({**reply, "result_image": None})])
    with pytest.raises(perception.PerceptionError, match="usable contact JPEG"):
        perception.contact_b64(arm, client=client.client)


def test_numbered_overlay_preserves_source(monkeypatch, jpeg):
    pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    image = pytest.importorskip("PIL.Image")
    mount, data = jpeg
    payload = {"mode": "tile_pair", "result_image": "view.jpg"}
    numbered = [(1, {}, np.array([64.1, 64.0])), (2, {}, None)]
    annotated = perception.annotated_b64(payload, numbered)
    assert annotated is not None
    with image.open(BytesIO(base64.b64decode(annotated))) as result:
        assert result.getpixel((64, 45))[0] > 200
    assert (mount / "view.jpg").read_bytes() == data
    assert perception.annotated_b64({**payload, "mode": "holes"}, numbered) is None

    monkeypatch.setitem(sys.modules, "cv2", None)
    assert perception.annotated_b64(payload, numbered) is None
    assert base64.b64decode(perception.image_b64(payload)) == data
