import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.capture as capture_mod
from app.camera import _read
from app.capture import CaptureService
from app.main import create_app
from tests.test_api import FakeCamera, raw_frame


def wait_for(cond, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def counting_factory():
    stats = {"opened": 0, "closed": 0}

    class Counting(FakeCamera):
        def __enter__(self):
            stats["opened"] += 1
            return self

        def __exit__(self, *exc):
            stats["closed"] += 1

    return Counting, stats


def test_thermal_camera_is_closed_until_someone_watches():
    factory, stats = counting_factory()
    svc = CaptureService(camera_factory=factory, idle_stop_seconds=0.3)
    with TestClient(create_app(svc, thermal_on_demand=True)) as c:
        time.sleep(0.2)
        assert stats["opened"] == 0 and svc.status()["state"] == "stopped"  # e.g. user is on Robocop

        with c.websocket_connect("/ws/stream") as ws:  # Predator tab opens
            assert ws.receive_json()["width"] == 256
            ws.receive_bytes()
            assert stats["opened"] == 1 and svc.status()["state"] == "streaming"

        # Predator tab left: the camera is released after the grace period
        assert wait_for(lambda: stats["closed"] == 1 and svc.status()["state"] == "stopped")

        with c.websocket_connect("/ws/stream") as ws:  # and comes back when needed
            assert ws.receive_json()["seq"] >= 1
            ws.receive_bytes()
        assert stats["opened"] == 2


def test_quick_reconnect_keeps_the_camera_open():
    factory, stats = counting_factory()
    svc = CaptureService(camera_factory=factory, idle_stop_seconds=1.0)
    with TestClient(create_app(svc, thermal_on_demand=True)) as c:
        with c.websocket_connect("/ws/stream") as ws:
            ws.receive_json()
            ws.receive_bytes()
        with c.websocket_connect("/ws/stream") as ws:  # page reload: back within the grace period
            ws.receive_json()
            ws.receive_bytes()
            time.sleep(1.3)  # the first disconnect's timer fired meanwhile: it must NOT close the camera
            assert stats["opened"] == 1 and stats["closed"] == 0
            assert svc.status()["state"] == "streaming"
        assert wait_for(lambda: stats["closed"] == 1, 4)  # and the last client leaving does release it


def test_two_clients_one_camera():
    factory, stats = counting_factory()
    svc = CaptureService(camera_factory=factory, idle_stop_seconds=0.2)
    with TestClient(create_app(svc, thermal_on_demand=True)) as c:
        with c.websocket_connect("/ws/stream") as a, c.websocket_connect("/ws/stream") as b:
            a.receive_json()
            b.receive_json()
            assert stats["opened"] == 1
        assert wait_for(lambda: stats["closed"] == 1)


def test_default_app_still_starts_the_camera_immediately():
    factory, stats = counting_factory()
    svc = CaptureService(camera_factory=factory)
    with TestClient(create_app(svc)):  # thermal_on_demand=False (used by the other tests and scripts)
        assert wait_for(lambda: svc.status()["state"] == "streaming")
        assert stats["opened"] == 1


def test_reconnect_reuses_known_camera_index_until_opening_fails(monkeypatch):
    monkeypatch.setattr(capture_mod, "RECONNECT_DELAY", 0.05)
    seen = []  # index each new camera object had when it was entered (None = would scan)

    class Scanning:
        n = 0

        def __init__(self):
            Scanning.n += 1
            self.me = Scanning.n
            self.index = None
            self.reads = 0

        def __enter__(self):
            seen.append(self.index)
            if self.me == 2:
                raise RuntimeError("cannot open camera index 5")  # remembered index no longer works
            if self.index is None:
                self.index = 5  # what find_p2_pro would have found
            return self

        def __exit__(self, *exc):
            pass

        def read(self):
            self.reads += 1
            time.sleep(0.005)
            if self.me == 1 and self.reads > 3:
                raise RuntimeError("camera returned no valid P2 Pro frame")  # hiccup while streaming
            return raw_frame()

    svc = CaptureService(camera_factory=Scanning)
    svc.start()
    try:
        assert wait_for(lambda: len(seen) >= 3 and svc.status()["state"] == "streaming")
        assert seen[:3] == [None, 5, None]  # scan, reuse after the hiccup, scan again after a failed open
    finally:
        svc.stop()


def test_read_waits_out_a_short_stall():
    class Cap:
        def __init__(self, fail):
            self.fail = fail

        def read(self):
            if self.fail > 0:
                self.fail -= 1
                return False, None
            return True, np.zeros((1, 4), np.uint8)

    assert _read(Cap(fail=30), attempts=100, delay=0) is not None  # stall shorter than the allowance
    assert _read(Cap(fail=1000), attempts=100, delay=0) is None  # real loss: give up, caller reconnects
    assert _read(Cap(fail=11)) is None  # warm-up default stays short (10 attempts)


class LiveServer:
    """The app on a real uvicorn server (TestClient cancels handlers on disconnect, uvicorn does not)."""

    def __init__(self, app):
        import socket
        import threading

        import uvicorn

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="error"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self):
        self.thread.start()
        assert wait_for(lambda: self.server.started, 10)
        return self

    def __exit__(self, *exc):
        self.server.should_exit = True
        self.thread.join(timeout=10)


def test_stalled_camera_is_released_after_the_viewer_leaves(monkeypatch):
    """A camera that delivers no frames (stalled, retrying) must not stay 'in use' once the viewer is gone.
    With no frames the stream handler never sends anything, so it must notice the disconnect itself."""
    from websockets.sync.client import connect

    monkeypatch.setattr(capture_mod, "RECONNECT_DELAY", 0.05)
    opened = {"n": 0}

    class Dead(FakeCamera):
        def __enter__(self):
            opened["n"] += 1
            raise RuntimeError("camera returned no valid P2 Pro frame")

    svc = CaptureService(camera_factory=Dead, idle_stop_seconds=0.2)
    with LiveServer(create_app(svc, thermal_on_demand=True)) as srv:
        ws = connect(f"ws://127.0.0.1:{srv.port}/ws/stream")
        assert wait_for(lambda: opened["n"] >= 3)  # retrying while someone watches
        ws.close()  # the Predator tab is left
        assert wait_for(lambda: svc._clients == 0, 3), "stream handler never noticed the viewer left"
        assert wait_for(lambda: svc.status()["state"] == "stopped", 3)
        n = opened["n"]
        time.sleep(0.5)
        assert opened["n"] == n  # and it really stopped retrying


def test_working_camera_is_released_when_the_viewer_leaves_on_a_real_server():
    from websockets.sync.client import connect

    factory, stats = counting_factory()
    svc = CaptureService(camera_factory=factory, idle_stop_seconds=0.2)
    with LiveServer(create_app(svc, thermal_on_demand=True)) as srv:
        assert stats["opened"] == 0  # e.g. the user starts on the Robocop tab
        ws = connect(f"ws://127.0.0.1:{srv.port}/ws/stream")
        assert isinstance(ws.recv(timeout=5), str)  # JSON meta
        assert isinstance(ws.recv(timeout=5), bytes)  # JPEG
        assert stats["opened"] == 1
        ws.close()
        assert wait_for(lambda: stats["closed"] == 1 and svc.status()["state"] == "stopped", 4)
