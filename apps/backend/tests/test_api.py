import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.capture import CaptureService, Config, transform
from app.main import create_app
from app.thermal import FRAME_BYTES, HALF, WIDTH
import app.main as main_mod


def raw_frame(hot=(10, 30)) -> np.ndarray:
    raw = np.full((HALF, WIDTH), int((20 + 273.15) * 64), np.uint16)
    raw[hot[0], hot[1]] = int((40 + 273.15) * 64)
    top = np.zeros((HALF, WIDTH, 2), np.uint8)
    bottom = raw.astype("<u2").view(np.uint8).reshape(HALF, WIDTH, 2)
    return np.concatenate([top, bottom]).reshape(1, FRAME_BYTES)


class FakeCamera:
    index = 7

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def read(self):
        time.sleep(0.005)
        return raw_frame()


class BrokenCamera(FakeCamera):
    def __enter__(self):
        raise RuntimeError("P2 Pro not found")


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(main_mod, "SNAPSHOT_DIR", tmp_path)
    svc = CaptureService(camera_factory=FakeCamera)
    with TestClient(create_app(svc)) as c:
        for _ in range(200):
            if svc.latest():
                break
            time.sleep(0.01)
        yield c


def test_status(client):
    s = client.get("/api/status").json()
    assert s["state"] == "streaming" and s["camera_index"] == 7
    assert (s["width"], s["height"]) == (WIDTH, HALF)


def test_temp_at_and_bounds(client):
    r = client.get("/api/temp", params={"x": 30, "y": 10}).json()
    assert r["celsius"] == pytest.approx(40.0, abs=0.05)
    assert client.get("/api/temp", params={"x": 256, "y": 0}).status_code == 422
    assert client.get("/api/temp", params={"x": -1, "y": 0}).status_code == 422


def test_temps_binary(client):
    r = client.get("/api/temps")
    arr = np.frombuffer(r.content, "<f4").reshape(int(r.headers["x-height"]), int(r.headers["x-width"]))
    assert arr.shape == (HALF, WIDTH) and arr[10, 30] == pytest.approx(40.0, abs=0.05)


def test_config_offset_and_validation(client):
    ok = client.post("/api/config", json={"offset": 2.0, "colormap": "turbo"})
    assert ok.status_code == 200
    seq = client.get("/api/status").json()["frames"]
    for _ in range(200):  # wait for a frame rendered with the new config
        if client.get("/api/status").json()["frames"] > seq + 1:
            break
        time.sleep(0.01)
    assert client.get("/api/temp", params={"x": 30, "y": 10}).json()["celsius"] == pytest.approx(42.0, abs=0.05)
    assert client.post("/api/config", json={"colormap": "nope"}).status_code == 422
    assert client.post("/api/config", json={"range_mode": "manual"}).status_code == 422
    assert client.post("/api/config", json={"range_mode": "manual", "vmin": 30, "vmax": 10}).status_code == 422


def test_frame_jpg_and_snapshot(client, tmp_path):
    assert client.get("/api/frame.jpg").content[:2] == b"\xff\xd8"
    r = client.post("/api/snapshot").json()
    assert (tmp_path / r["png"].split("/")[-1]).exists()
    assert len(open(r["csv"]).read().splitlines()) == HALF


def test_websocket_stream(client):
    with client.websocket_connect("/ws/stream") as ws:
        meta = ws.receive_json()
        jpeg = ws.receive_bytes()
    assert meta["max"] == pytest.approx(40.0, abs=0.05) and meta["max_xy"] == [30, 10]
    assert jpeg[:2] == b"\xff\xd8"


def test_transform_mirror_rotate():
    a = np.arange(6).reshape(2, 3)
    assert transform(a, Config(mirror=True))[0].tolist() == [2, 1, 0]
    assert transform(a, Config(rotate=90)).shape == (3, 2)
    assert transform(a, Config(rotate=90)).tolist() == [[3, 0], [4, 1], [5, 2]]  # clockwise
    assert transform(a, Config(rotate=180)).tolist() == [[5, 4, 3], [2, 1, 0]]


def test_reports_disconnected_camera():
    svc = CaptureService(camera_factory=BrokenCamera)
    svc.start()
    try:
        for _ in range(200):
            if svc.status()["state"] == "disconnected":
                break
            time.sleep(0.01)
        s = svc.status()
        assert s["state"] == "disconnected" and "not found" in s["error"]
    finally:
        svc.stop()


def test_predator_is_the_default_colormap_and_can_be_chosen(client):
    assert client.get("/api/config").json()["colormap"] == "predator"
    assert client.post("/api/config", json={"colormap": "inferno"}).json()["colormap"] == "inferno"
    assert client.post("/api/config", json={"colormap": "predator"}).status_code == 200
    assert client.post("/api/config", json={"colormap": "predator-nope"}).status_code == 422
    assert client.get("/api/frame.jpg").content[:2] == b"\xff\xd8"


def test_built_web_page_is_served_next_to_the_api(tmp_path):
    (tmp_path / "index.html").write_text("<html>targetcam page</html>")
    (tmp_path / "app.js").write_text("console.log(1)")
    with TestClient(create_app(CaptureService(camera_factory=FakeCamera), web_dir=tmp_path)) as client:
        assert "targetcam page" in client.get("/").text
        assert client.get("/app.js").status_code == 200
        assert client.get("/api/status").status_code == 200  # the API is not shadowed by the page


def test_without_a_built_page_the_api_still_works(tmp_path):
    with TestClient(create_app(CaptureService(camera_factory=FakeCamera), web_dir=tmp_path)) as client:
        assert client.get("/").status_code == 404
        assert client.get("/api/status").status_code == 200
