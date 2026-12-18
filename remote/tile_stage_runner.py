#!/usr/bin/env python3
"""Robot-side broker for one reviewed tile stage, not a second SDK client."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import tempfile
import time


LEASE_S = 3.0
MOTION_OPERATIONS = {"apply", "correct", "retry_grasp", "retract", "align_pose", "reinsert",
                     "restart_servo", "return_servo"}


def _heartbeat(fd: int, timeout: float) -> bool | None:
    if not select.select([fd], [], [], timeout)[0]:
        return None
    data = os.read(fd, 256)
    return bool(data) and all(byte == ord(".") for byte in data)


def _terminate(child: subprocess.Popen) -> None:
    # Give the driver time to stop its tool and close the SDK in its SIGTERM handler.
    for sig, timeout in ((signal.SIGTERM, 2), (signal.SIGKILL, 2)):
        try:
            os.killpg(child.pid, sig)
        except ProcessLookupError:
            break
        try:
            child.wait(timeout=timeout)
            break
        except subprocess.TimeoutExpired:
            pass


def dispatch(driver: Path, request: dict, lock_path: Path, lease_fd: int | None = None) -> dict:
    op = request.get("operation")
    if not isinstance(op, str) or op not in MOTION_OPERATIONS | {"describe", "inspect"}:
        return {"ok": False, "status": "bad_params"}
    if not driver.is_file():
        return {"ok": False, "status": "program_missing", "message": "no reviewed tile-stage driver installed"}
    motion = op in MOTION_OPERATIONS
    if motion and not request.get("after"):
        return {"ok": False, "status": "stale_scene", "message": "motion needs a preceding observation"}
    with lock_path.open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"ok": False, "status": "controller_busy", "message": "another tile-stage request owns the lock"}
        if motion and (lease_fd is None or _heartbeat(lease_fd, LEASE_S) is not True):
            return {"ok": False, "status": "cancelled", "message": "no operator heartbeat; driver not started"}
        # The driver is a reviewed robot-side file, never a command produced by
        # a model. It must release its SDK session (if any) before returning.
        with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as output, \
             tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as errors, subprocess.Popen(
            [sys.executable, str(driver), "--request", json.dumps(request, ensure_ascii=False)],
            stdin=subprocess.DEVNULL, stdout=output, stderr=errors, start_new_session=True,
            pass_fds=(lock.fileno(),),
        ) as child:
            stage_id = str(request.get("stage_id") or "")
            unwinds_grip = stage_id.endswith((
                "lower_return_before_22", "lower_return_22",
            )) or any(stage_id.endswith(f"point_{n}") for n in range(1, 27))
            deadline = time.monotonic() + (
                180 if op == "reinsert" else 150 if (motion and unwinds_grip) else 55 if motion else 55
            )
            lease_deadline = time.monotonic() + LEASE_S
            try:
                while child.poll() is None:
                    now = time.monotonic()
                    if now >= deadline:
                        return {"ok": False, "status": "timeout", "message": "robot-side driver deadline exceeded"}
                    if motion:
                        heartbeat = _heartbeat(lease_fd, 0.1)
                        if heartbeat is False or now >= lease_deadline:
                            return {"ok": False, "status": "cancelled", "message": "operator heartbeat ended"}
                        if heartbeat:
                            lease_deadline = time.monotonic() + LEASE_S
                    else:
                        time.sleep(0.1)
            finally:
                if child.poll() is None:
                    _terminate(child)
            output.seek(0)
            errors.seek(0)
            stdout, stderr = output.read(), errors.read()
        for line in reversed(stdout.splitlines()):
            if not line.startswith("KXD_STAGE "):
                continue
            try:
                reply = json.loads(line.removeprefix("KXD_STAGE "))
            except ValueError:
                continue
            if isinstance(reply, dict) and (child.returncode == 0 or reply.get("ok") is False):
                return reply
        if child.returncode != 0:
            detail = stderr.strip().splitlines()
            tail = detail[-1][:300] if detail else f"exit {child.returncode}"
            return {"ok": False, "status": "driver_failed", "message": f"driver exited {child.returncode}: {tail}"}
    return {"ok": False, "status": "bad_reply", "message": "driver returned no stage result"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driver", type=Path, required=True)
    parser.add_argument("--request", required=True, help="structured stage request")
    args = parser.parse_args()
    request = json.loads(args.request)
    try:
        result = dispatch(args.driver, request, Path.home() / ".kxd-marvin-stage.lock", sys.stdin.fileno())
    except OSError as exc:
        result = {"ok": False, "status": "driver_failed", "message": str(exc)}
    print("KXD_STAGE " + json.dumps({**result, "request_id": request.get("request_id")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
