import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.capture import CaptureService
from app.main import create_app
from app.ai import Detection, parse_prompt
from app.robocop import HOLD_FRAMES, AiTracker, Box, ColorTracker, RobocopService, VisibleCamera, list_cameras, looks_like_p2, probe
from tests.test_api import FakeCamera as FakeThermal

W, H = 320, 240
RNG = np.random.default_rng(1)
BACKGROUND = RNG.integers(60, 120, (H, W, 3), dtype=np.uint8)
PATCH = RNG.integers(0, 255, (40, 40, 3), dtype=np.uint8)  # the "pen": a textured patch


class FakeWebcam(VisibleCamera):
    """Textured patch moving 1 px per frame to the right over a fixed background."""

    def __init__(self, index):
        super().__init__(index)
        self.x = 100

    def open(self):
        return self

    def close(self):
        pass

    def read(self):
        time.sleep(0.005)
        frame = BACKGROUND.copy()
        self.x = min(self.x + 1, W - 41)
        frame[100:140, self.x:self.x + 40] = PATCH
        return frame


class BrokenWebcam(FakeWebcam):
    def open(self):
        raise RuntimeError("cannot open camera index 9")


class StubTracker:
    """Always selects fine, then loses the target on the next update."""
    name = "lock"
    detail = "stub"
    reacquires = False
    needs_selection = True
    note = None

    def reset(self):
        pass

    def select(self, frame, box):
        return True

    def update(self, frame):
        return None


def wait_for(cond, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture
def robo():
    svc = RobocopService(camera_factory=FakeWebcam)
    yield svc
    svc.stop()


def test_streams_without_target(robo):
    robo.start_camera(3)
    assert wait_for(lambda: robo.latest() is not None)
    f = robo.latest()
    assert (f.width, f.height) == (W, H) and f.state == "no_target" and f.box is None
    assert f.jpeg[:2] == b"\xff\xd8"
    s = robo.status()
    assert s["state"] == "streaming" and s["camera_index"] == 3
    assert s["method"] == "color" and s["methods"] == ["ai", "auto", "color", "lock"]


def test_lock_follows_moving_target(robo):
    robo.set_method("lock")  # the OpenCV tracker; the default is colour
    robo.start_camera(0)
    assert wait_for(lambda: robo.latest() is not None)
    # patch starts near x=100..140, y=100..140 (it moves 1 px per frame)
    robo.select_target(110 / W, 100 / H, 40 / W, 40 / H)
    assert wait_for(lambda: robo.latest().state == "locked")
    seq = robo.latest().seq
    assert wait_for(lambda: robo.latest().seq > seq + 30)  # let it move 30 px
    f = robo.latest()
    assert f.state == "locked" and f.box is not None
    cx = f.box.x + f.box.w / 2
    assert 100 < cx < W - 20 and abs((f.box.y + f.box.h / 2) - 120) < 20
    assert robo.status()["tracker"] in ("mil", "csrt", "vit")


def test_clear_target(robo):
    robo.start_camera(0)
    assert wait_for(lambda: robo.latest() is not None)
    robo.select_target(0.3, 0.4, 0.12, 0.16)
    assert wait_for(lambda: robo.latest().state == "locked")
    robo.clear_target()
    assert wait_for(lambda: robo.latest().state == "no_target" and robo.latest().box is None)


def test_lost_target():
    svc = RobocopService(camera_factory=FakeWebcam, tracker_factories={"lock": StubTracker})
    try:
        svc.start_camera(0)
        assert wait_for(lambda: svc.latest() is not None)
        svc.select_target(0.3, 0.4, 0.12, 0.16)
        assert wait_for(lambda: svc.latest().state == "lost")
        assert svc.latest().box is None and svc.status()["target"] == "lost"
    finally:
        svc.stop()


def test_rejects_bad_box_and_method(robo):
    with pytest.raises(ValueError):
        robo.select_target(0.9, 0.9, 0.5, 0.5 + 0.6)
    with pytest.raises(ValueError):
        robo.select_target(0.1, 0.1, 0.0, 0.2)
    with pytest.raises(ValueError):
        robo.set_method("magic")


def test_reports_disconnected():
    svc = RobocopService(camera_factory=BrokenWebcam)
    try:
        svc.start_camera(9)
        assert wait_for(lambda: svc.status()["state"] == "disconnected")
        assert "cannot open" in svc.status()["error"]
    finally:
        svc.stop()


def test_list_cameras_filters():
    infos = {0: {"index": 0, "width": 640, "height": 480},
             1: {"index": 1, "width": 256, "height": 384},  # the P2 Pro: never offered
             2: None,  # does not open
             3: {"index": 3, "width": 1280, "height": 720},
             4: {"index": 4, "width": 640, "height": 480}}  # excluded (thermal in use)
    cams = list_cameras(exclude={4}, max_index=6, prober=lambda i: infos.get(i))
    assert [c["index"] for c in cams] == [0, 3]
    assert looks_like_p2(256, 192) and not looks_like_p2(640, 480)


# ---- HTTP / WebSocket layer ----

@pytest.fixture
def client():
    thermal = CaptureService(camera_factory=FakeThermal)  # camera_index 7
    robo = RobocopService(camera_factory=FakeWebcam)
    with TestClient(create_app(thermal, robo)) as c:
        yield c


def test_api_flow(client):
    assert client.get("/api/robocop/status").json()["state"] == "stopped"
    assert client.post("/api/robocop/camera", json={"index": 7}).status_code == 409  # thermal camera
    assert client.post("/api/robocop/camera", json={"index": -1}).status_code == 422
    assert client.post("/api/robocop/camera", json={"index": 0}).status_code == 200
    assert wait_for(lambda: client.get("/api/robocop/frame.jpg").status_code == 200)
    assert client.post("/api/robocop/target", json={"x": 0.34, "y": 0.41, "w": 0.12, "h": 0.17}).status_code == 200
    assert client.post("/api/robocop/target", json={"x": 0.9, "y": 0.1, "w": 0.0, "h": 0.1}).status_code == 422
    assert wait_for(lambda: client.get("/api/robocop/status").json()["target"] == "locked")
    assert client.post("/api/robocop/method", json={"method": "magic"}).status_code == 422
    assert client.delete("/api/robocop/target").status_code == 200
    assert wait_for(lambda: client.get("/api/robocop/status").json()["target"] == "no_target")
    assert client.post("/api/robocop/stop").json()["state"] == "stopped"


def test_websocket_meta_has_target_offset(client):
    client.post("/api/robocop/camera", json={"index": 0})
    assert wait_for(lambda: client.get("/api/robocop/frame.jpg").status_code == 200)
    client.post("/api/robocop/target", json={"x": 0.34, "y": 0.41, "w": 0.12, "h": 0.17})
    robo = client.app.state.robocop
    assert wait_for(lambda: robo.latest() is not None and robo.latest().state == "locked")
    with client.websocket_connect("/ws/robocop") as ws:
        meta = ws.receive_json()
        assert ws.receive_bytes()[:2] == b"\xff\xd8"
    assert meta["state"] == "locked" and meta["width"] == W
    t = meta["target"]
    assert -1 <= t["dx"] <= 1 and -1 <= t["dy"] <= 1 and t["w"] > 0


def test_list_cameras_stops_after_consecutive_misses():
    seen = []

    def prober(i):
        seen.append(i)
        return {"index": i, "width": 640, "height": 480} if i in (0, 4) else None

    assert [c["index"] for c in list_cameras(max_index=8, prober=prober)] == [0]
    assert seen == [0, 1, 2]  # 1 and 2 missed: stop, never reaches 4


def test_list_cameras_continues_past_excluded_index():
    prober = lambda i: {"index": i, "width": 640, "height": 480} if i in (0, 2) else None
    # index 1 is the thermal camera in use: not a miss, so 2 is still found
    assert [c["index"] for c in list_cameras(exclude={1}, max_index=6, prober=prober)] == [0, 2]


def test_probe_survives_hang_crash_and_garbage(monkeypatch):
    import subprocess
    import app.robocop as r

    def hang(*a, **k):
        raise subprocess.TimeoutExpired(cmd="x", timeout=1)

    monkeypatch.setattr(r.subprocess, "run", hang)
    assert probe(0) is None

    class Done:
        def __init__(self, code, out):
            self.returncode, self.stdout = code, out

    monkeypatch.setattr(r.subprocess, "run", lambda *a, **k: Done(-1073741819, ""))  # access violation
    assert probe(0) is None
    monkeypatch.setattr(r.subprocess, "run", lambda *a, **k: Done(0, "garbage"))
    assert probe(0) is None
    monkeypatch.setattr(r.subprocess, "run", lambda *a, **k: Done(0, 'warn\n{"index": 2, "width": 640, "height": 480}\n'))
    assert probe(2) == {"index": 2, "width": 640, "height": 480}


def test_probe_cli_really_runs_without_camera():
    t0 = time.time()
    assert probe(0, timeout=20) is None  # no webcam in the sandbox: a clean None, not an exception
    assert time.time() - t0 < 20


# ---- colour tracker ----

def orange_scene(patches, size=(240, 320)):
    """Gray noisy background with orange (BGR 0,128,255) rectangles given as (x, y, w, h)."""
    rng = np.random.default_rng(5)
    frame = rng.integers(90, 130, (*size, 3), dtype=np.uint8)
    frame[..., 2] = frame[..., 1] = frame[..., 0]  # neutral gray
    for x, y, w, h in patches:
        frame[y:y + h, x:x + w] = (0, 128, 255)
    return frame


def centre(b):
    return b.x + b.w / 2, b.y + b.h / 2


def test_color_learns_from_box_with_mostly_background():
    t = ColorTracker()
    # thin "pen" 8x60 inside a much larger box: most of the box is background
    assert t.select(orange_scene([(100, 80, 8, 60)]), Box(70, 60, 80, 100))
    assert t.detail.startswith("hue")
    b = t.update(orange_scene([(140, 90, 8, 60)]))  # pen moved 40 px right, 10 down
    assert b is not None and abs(centre(b)[0] - 144) < 6 and abs(centre(b)[1] - 120) < 6


def test_color_select_fails_on_grey_background():
    t = ColorTracker()
    assert not t.select(orange_scene([]), Box(10, 10, 80, 80))
    assert "colour" in t.note


def test_color_holds_then_loses_then_reacquires():
    t = ColorTracker()
    t.select(orange_scene([(100, 80, 8, 60)]), Box(90, 70, 30, 80))
    empty = orange_scene([])
    for _ in range(HOLD_FRAMES):
        assert t.update(empty) is not None  # brief gap: last box is held
    assert t.update(empty) is None  # gone for good
    b = t.update(orange_scene([(250, 150, 8, 60)]))  # comes back somewhere else
    assert b is not None and abs(centre(b)[0] - 254) < 6


def test_color_prefers_blob_near_previous_position():
    t = ColorTracker()
    t.select(orange_scene([(100, 80, 8, 60)]), Box(90, 70, 30, 80))
    # a much bigger orange object far away must not steal the lock
    b = t.update(orange_scene([(104, 82, 8, 60), (230, 20, 60, 90)]))
    assert b is not None and abs(centre(b)[0] - 108) < 6


class OrangeWebcam(FakeWebcam):
    def read(self):
        time.sleep(0.005)
        self.x = min(self.x + 1, W - 20)
        return orange_scene([(self.x, 100, 8, 60)])


def test_service_color_locks_and_reports_note_on_failure():
    svc = RobocopService(camera_factory=OrangeWebcam)
    try:
        svc.start_camera(0)
        assert wait_for(lambda: svc.latest() is not None)
        svc.select_target(0.0, 0.0, 0.1, 0.1)  # grey corner: nothing to learn
        assert wait_for(lambda: svc.status()["note"] is not None)
        assert svc.status()["target"] == "no_target"
        svc.select_target(0.25, 0.3, 0.2, 0.5)  # around the pen (x 100..., y 100..160)
        assert wait_for(lambda: svc.latest().state == "locked" and svc.latest().box is not None)
        assert svc.status()["note"] is None and svc.status()["tracker"].startswith("hue")
    finally:
        svc.stop()


class FlickerTracker(StubTracker):
    """Loses the target for 3 updates, then finds it again."""
    reacquires = True

    def __init__(self):
        self.calls = 0

    def update(self, frame):
        self.calls += 1
        return Box(10, 10, 20, 20) if self.calls > 3 else None


def test_service_reacquires_after_lost():
    svc = RobocopService(camera_factory=FakeWebcam, tracker_factories={"lock": FlickerTracker})
    try:
        svc.start_camera(0)
        assert wait_for(lambda: svc.latest() is not None)
        svc.select_target(0.3, 0.4, 0.12, 0.16)
        assert wait_for(lambda: svc.latest().state == "lost", 3)
        assert wait_for(lambda: svc.latest().state == "locked" and svc.latest().box is not None, 3)
    finally:
        svc.stop()


def test_color_shape_outlines_the_pen():
    t = ColorTracker()
    assert t.shape is None
    t.select(orange_scene([(100, 80, 8, 60)]), Box(70, 60, 80, 100))
    b = t.update(orange_scene([(120, 90, 8, 60)]))
    xs = [p[0] for p in t.shape]
    ys = [p[1] for p in t.shape]
    assert len(t.shape) >= 3
    assert min(xs) >= b.x - 1 and max(xs) <= b.x + b.w + 1 and min(ys) >= b.y - 1 and max(ys) <= b.y + b.h + 1
    assert max(ys) - min(ys) > 50  # long and thin, like the pen
    for _ in range(HOLD_FRAMES + 1):
        t.update(orange_scene([]))
    assert t.shape is None
    t.reset()
    assert t.shape is None


def test_websocket_sends_shape_for_colour_and_none_for_lock():
    thermal = CaptureService(camera_factory=FakeThermal)
    robo = RobocopService(camera_factory=OrangeWebcam)
    with TestClient(create_app(thermal, robo)) as c:
        c.post("/api/robocop/camera", json={"index": 0})
        assert wait_for(lambda: robo.latest() is not None)
        c.post("/api/robocop/target", json={"x": 0.25, "y": 0.3, "w": 0.2, "h": 0.5})
        assert wait_for(lambda: robo.latest().state == "locked" and robo.latest().box is not None)
        with c.websocket_connect("/ws/robocop") as ws:
            meta = ws.receive_json()
            ws.receive_bytes()
        shape = meta["target"]["shape"]
        assert shape and len(shape) >= 3 and all(len(pt) == 2 for pt in shape)
        c.post("/api/robocop/method", json={"method": "lock"})
        c.post("/api/robocop/target", json={"x": 0.25, "y": 0.3, "w": 0.2, "h": 0.5})
        assert wait_for(lambda: robo.latest().state == "locked" and robo.latest().box is not None)
        assert wait_for(lambda: robo.latest().shape is None)  # the OpenCV tracker only knows a box


class StaticOrangeWebcam(FakeWebcam):
    """A fixed orange pen at x 60..68 (left side of the raw camera image)."""

    def read(self):
        time.sleep(0.005)
        return orange_scene([(60, 100, 8, 60)])


def test_mirror_flips_image_and_tracking_coordinates():
    svc = RobocopService(camera_factory=StaticOrangeWebcam)
    try:
        assert svc.status()["mirror"] is False
        svc.start_camera(0)
        assert wait_for(lambda: svc.latest() is not None)
        svc.select_target(40 / W, 90 / H, 50 / W, 80 / H)
        assert wait_for(lambda: svc.latest().state == "locked" and svc.latest().box is not None)
        left_cx = centre(svc.latest().box)[0]
        assert left_cx < W / 2

        svc.set_mirror(True)  # the lock is on the wrong side now, so it is dropped
        assert svc.status()["mirror"] is True
        assert wait_for(lambda: svc.latest().state == "no_target")
        svc.select_target((W - 70) / W, 90 / H, 50 / W, 80 / H)  # same pen, now on the right
        assert wait_for(lambda: svc.latest().state == "locked" and svc.latest().box is not None)
        assert abs(centre(svc.latest().box)[0] - (W - left_cx)) < 6

        svc.set_mirror(True)  # no change: a lock must stay
        time.sleep(0.1)
        assert svc.latest().state == "locked"
    finally:
        svc.stop()


def test_mirror_endpoint(client):
    assert client.get("/api/robocop/status").json()["mirror"] is False
    assert client.post("/api/robocop/mirror", json={"mirror": True}).json()["mirror"] is True
    assert client.post("/api/robocop/mirror", json={"mirror": "maybe"}).status_code == 422
    assert client.post("/api/robocop/mirror", json={"mirror": False}).json()["mirror"] is False


def test_app_mirrors_by_default_but_service_does_not():
    assert RobocopService().status()["mirror"] is False
    with TestClient(create_app(CaptureService(camera_factory=FakeThermal))) as c:
        assert c.get("/api/robocop/status").json()["mirror"] is True


# ---- AI method (fake detectors; the real models are downloaded on first use) ----

class OrangeFinder:
    """Stands in for the AI model: 'detects' the orange pen by colour and records the classes asked for."""

    def __init__(self):
        self.calls = []

    def detect(self, frame, classes):
        self.calls.append(list(classes))
        import cv2
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = ((hsv[..., 0] > 5) & (hsv[..., 0] < 25) & (hsv[..., 1] > 150)).astype(np.uint8)
        x, y, w, h = cv2.boundingRect(mask)
        return [Detection(x, y, w, h, classes[0], 0.9)] if w and h else []


def poll_update(tracker, frame_fn, cond, timeout=5.0):
    """Call tracker.update like the video loop does until cond(box) holds."""
    end = time.time() + timeout
    box = None
    while time.time() < end:
        box = tracker.update(frame_fn())
        if cond(box):
            return box
        time.sleep(0.01)
    return box


def test_parse_prompt():
    assert parse_prompt(" Pen, scissors ,, PEN ") == ["pen", "scissors"]
    assert parse_prompt("  ,  ") == []
    assert len(parse_prompt(",".join(f"w{i}" for i in range(20)))) == 8


def test_ai_tracker_finds_pen_without_a_box():
    finder = OrangeFinder()
    t = AiTracker(detector_factory=lambda: finder, prompt="pen")
    try:
        assert t.needs_selection is False and t.reacquires is True
        assert t.update(orange_scene([])) is None  # first call only submits the frame
        box = poll_update(t, lambda: orange_scene([(150, 90, 8, 60)]), lambda b: b is not None)
        assert box is not None and abs(centre(box)[0] - 154) < 8 and abs(centre(box)[1] - 120) < 8
        assert finder.calls and finder.calls[0] == ["pen"]
        # between detections the colour follower takes over and provides the outline
        poll_update(t, lambda: orange_scene([(150, 90, 8, 60)]), lambda b: t.shape is not None)
        assert t.shape is not None
        assert t.note is None
    finally:
        t.close()


def test_ai_tracker_drops_target_after_empty_detections():
    finder = OrangeFinder()
    t = AiTracker(detector_factory=lambda: finder)
    try:
        assert poll_update(t, lambda: orange_scene([(150, 90, 8, 60)]), lambda b: b is not None) is not None
        assert poll_update(t, lambda: orange_scene([]), lambda b: b is None) is None  # pen gone
        assert t.shape is None
        assert poll_update(t, lambda: orange_scene([(40, 50, 8, 60)]), lambda b: b is not None) is not None  # back
    finally:
        t.close()


def test_ai_tracker_prompt_change_reaches_detector():
    finder = OrangeFinder()
    t = AiTracker(detector_factory=lambda: finder)
    try:
        poll_update(t, lambda: orange_scene([(150, 90, 8, 60)]), lambda b: b is not None)
        t.set_prompt("Cup, scissors")
        assert t.prompt == "cup, scissors" and "cup" in t.detail
        poll_update(t, lambda: orange_scene([(150, 90, 8, 60)]), lambda b: ["cup", "scissors"] in finder.calls)
        assert ["cup", "scissors"] in finder.calls
        with pytest.raises(ValueError):
            t.set_prompt(" , ")
    finally:
        t.close()




def test_ai_tracker_survives_detector_errors_and_recovers():
    state = {"n": 0}

    class Flaky(OrangeFinder):
        def detect(self, frame, classes):
            state["n"] += 1
            if state["n"] == 1:
                raise RuntimeError("download failed\nsecond line")
            return super().detect(frame, classes)

    t = AiTracker(detector_factory=Flaky)
    t.retry_delay = 0.05
    try:
        poll_update(t, lambda: orange_scene([(150, 90, 8, 60)]), lambda b: t.note is not None)
        assert t.note == "AI detector error: download failed"  # first line only
        box = poll_update(t, lambda: orange_scene([(150, 90, 8, 60)]), lambda b: b is not None)
        assert box is not None and t.note is None
    finally:
        t.close()


def test_service_ai_method_locks_without_selection():
    finder = OrangeFinder()
    svc = RobocopService(
        camera_factory=StaticOrangeWebcam,
        tracker_factories={"ai": lambda: AiTracker(detector_factory=lambda: finder)},
    )
    try:
        svc.start_camera(0)
        assert wait_for(lambda: svc.latest() is not None and svc.latest().state == "locked", 5)
        f = svc.latest()
        assert f.box is not None and abs(centre(f.box)[0] - 64) < 8
        s = svc.status()
        assert s["needs_selection"] is False and s["prompt"] == "face" and s["method"] == "ai"
        with pytest.raises(ValueError):
            svc.select_target(0.1, 0.1, 0.2, 0.2)
        svc.set_prompt("Cup")
        assert svc.status()["prompt"] == "cup"
        assert wait_for(lambda: ["cup"] in finder.calls)
    finally:
        svc.stop()


def test_api_ai_method_explains_that_a_pen_needs_the_auto_method(client):
    assert client.post("/api/robocop/method", json={"method": "ai"}).json()["needs_selection"] is False
    client.post("/api/robocop/prompt", json={"prompt": "pen"})
    client.post("/api/robocop/camera", json={"index": 0})
    assert wait_for(lambda: client.get("/api/robocop/frame.jpg").status_code == 200)
    assert wait_for(lambda: "Auto method" in (client.get("/api/robocop/status").json()["note"] or ""), 8)
    assert client.get("/api/robocop/status").json()["target"] == "no_target"
    assert client.post("/api/robocop/target", json={"x": 0.3, "y": 0.4, "w": 0.1, "h": 0.2}).status_code == 409
    assert client.post("/api/robocop/prompt", json={"prompt": "pen, scissors"}).json()["prompt"] == "pen, scissors"
    assert client.post("/api/robocop/prompt", json={"prompt": " , "}).status_code == 422
    assert client.post("/api/robocop/prompt", json={"prompt": ""}).status_code == 422
    client.post("/api/robocop/method", json={"method": "color"})
    assert client.get("/api/robocop/status").json()["needs_selection"] is True







# ---- AI: visible scores, sensitivity, sticky lock ----

class ScoredDetector:
    """Always 'sees' a pen at a fixed spot, with a score the test can change."""

    def __init__(self, score=0.5, at=(150, 90, 8, 60)):
        self.score, self.at = score, at

    def detect(self, frame, classes):
        if self.score is None:
            return []
        x, y, w, h = self.at
        return [Detection(x, y, w, h, classes[0], self.score)]


PEN_FRAME = lambda: orange_scene([(150, 90, 8, 60)])  # noqa: E731


def test_ai_reports_score_below_cutoff_and_sensitivity_fixes_it():
    det = ScoredDetector(score=0.06)
    t = AiTracker(detector_factory=lambda: det)
    try:
        assert t.min_score == pytest.approx(0.10)
        poll_update(t, PEN_FRAME, lambda b: t.info["runs"] >= 2)
        info = t.info
        assert info["best_score"] == pytest.approx(0.06) and info["best_label"] == "pen"  # visible
        assert info["ms"] is not None and info["min_score"] == pytest.approx(0.10)
        assert t.update(PEN_FRAME()) is None  # but below the cut-off: no target
        t.configure(min_score=0.05)  # user moves the slider down
        assert poll_update(t, PEN_FRAME, lambda b: b is not None) is not None
    finally:
        t.close()


def test_ai_sticky_lock_accepts_lower_score_near_previous_box_only(monkeypatch):
    import app.robocop as rc

    monkeypatch.setattr(rc, "AI_FOLLOW_SECONDS", 0.6)  # the colour follower alone may keep the lock this long
    det = ScoredDetector(score=0.5)
    t = AiTracker(detector_factory=lambda: det)
    try:
        assert poll_update(t, PEN_FRAME, lambda b: b is not None) is not None
        det.score = 0.07  # below 0.10, but above 0.6 * 0.10 and still in the same place: stays
        runs = t.info["runs"]
        poll_update(t, PEN_FRAME, lambda b: t.info["runs"] >= runs + 4)
        assert t.update(PEN_FRAME()) is not None
        det.at = (20, 20, 8, 60)  # a weak detection far away must NOT take over
        runs = t.info["runs"]
        poll_update(t, PEN_FRAME, lambda b: t.info["runs"] >= runs + 3)
        assert abs(centre(t.update(PEN_FRAME()))[0] - 154) < 12
        det.score = 0.03  # below even the sticky limit: the detector no longer confirms the pen, so the target goes
        assert poll_update(t, PEN_FRAME, lambda b: b is None, timeout=8) is None  # once the follower's time is up
    finally:
        t.close()


def test_ai_configure_validates_the_cutoff():
    det = ScoredDetector()
    t = AiTracker(detector_factory=lambda: det)
    try:
        with pytest.raises(ValueError):
            t.configure(min_score=0.0)
        t.configure(min_score=0.2)
        assert t.info["min_score"] == pytest.approx(0.2)
    finally:
        t.close()


def test_api_ai_settings(client):
    assert client.get("/api/robocop/status").json()["ai"] is None  # colour method: nothing to show
    client.post("/api/robocop/method", json={"method": "ai"})
    s = client.get("/api/robocop/status").json()
    assert s["ai"]["min_score"] == pytest.approx(0.10)
    r = client.post("/api/robocop/ai", json={"min_score": 0.04}).json()
    assert r["ai"]["min_score"] == pytest.approx(0.04)
    assert client.post("/api/robocop/ai", json={"min_score": 0.0}).status_code == 422
    assert client.post("/api/robocop/ai", json={"min_score": 5}).status_code == 422
    client.post("/api/robocop/method", json={"method": "color"})
    client.post("/api/robocop/method", json={"method": "ai"})  # the choice survives a method switch
    assert client.get("/api/robocop/status").json()["ai"]["min_score"] == pytest.approx(0.04)


# ---- colour learning must ignore what the surroundings have too (a pen in front of a face) ----

def hsv_bgr(h, s, v):
    return tuple(int(c) for c in cv2_hsv2bgr(h, s, v))


def cv2_hsv2bgr(h, s, v):
    import cv2
    return cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0]


def face_scene(pen_x, pen_y, size=(240, 320)):
    """Grey background, a big skin-coloured 'face' (hue 12, S 110) and a thin saturated orange 'pen'
    (hue 14, S 235) in front of it. Skin and pen hues overlap on purpose."""
    rng = np.random.default_rng(7)
    frame = rng.integers(90, 130, (*size, 3), dtype=np.uint8)
    frame[..., 2] = frame[..., 1] = frame[..., 0]
    skin = np.zeros((180, 160, 3), np.uint8)
    hsv = np.stack([
        np.full((180, 160), 12, np.uint8),
        rng.integers(95, 125, (180, 160), dtype=np.uint8),
        rng.integers(185, 215, (180, 160), dtype=np.uint8),
    ], axis=-1)
    import cv2
    skin = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    frame[30:210, 80:240] = skin
    frame[pen_y:pen_y + 60, pen_x:pen_x + 8] = hsv_bgr(14, 235, 255)
    return frame


def test_color_learns_the_pen_not_the_face_behind_it():
    t = ColorTracker()
    # the box (like the AI's detection box) holds the pen AND a lot of face
    assert t.select(face_scene(150, 70), Box(115, 55, 80, 90))
    b = t.update(face_scene(190, 100))  # the pen moved; the face did not
    assert b is not None
    assert b.w < 30 and b.h < 90, f"followed the face instead of the pen: {b}"
    assert abs(centre(b)[0] - 194) < 10 and abs(centre(b)[1] - 130) < 15


def test_color_still_learns_a_pen_on_a_plain_background():
    t = ColorTracker()
    assert t.select(orange_scene([(100, 80, 8, 60)]), Box(70, 60, 80, 100))
    b = t.update(orange_scene([(140, 90, 8, 60)]))
    assert b is not None and abs(centre(b)[0] - 144) < 6


def test_color_refuses_when_the_box_has_nothing_the_surroundings_lack():
    t = ColorTracker()
    # a box on the face only (no pen): the face colour is everywhere around it too
    assert not t.select(face_scene(10, 10), Box(120, 80, 60, 70))
    assert "stand" in t.note


# ---- AI + colour follower: staying on the pen when it passes in front of a face ----

def test_ai_follower_keeps_the_lock_after_detections_stop(monkeypatch):
    import app.robocop as rc

    monkeypatch.setattr(rc, "AI_STALE_SECONDS", 0.3)
    monkeypatch.setattr(rc, "AI_MISS_LIMIT", 2)
    monkeypatch.setattr(rc, "AI_FOLLOW_SECONDS", 1.5, raising=False)
    det = ScoredDetector(score=0.5)
    t = AiTracker(detector_factory=lambda: det)
    try:
        assert poll_update(t, PEN_FRAME, lambda b: b is not None) is not None
        det.score = None  # the detector stops finding the pen (it is in front of a face)
        time.sleep(0.7)  # longer than the "stale" limit; the pen is still plainly visible
        b = t.update(PEN_FRAME())
        assert b is not None and abs(centre(b)[0] - 154) < 8, "the colour follower should keep the lock"
        assert poll_update(t, PEN_FRAME, lambda b: b is None, timeout=5) is None  # but not forever unconfirmed
    finally:
        t.close()


def test_ai_weak_detection_elsewhere_cannot_take_over():
    det = ScoredDetector(score=0.5)  # the pen, at x 150..158
    t = AiTracker(detector_factory=lambda: det)
    try:
        assert poll_update(t, PEN_FRAME, lambda b: b is not None) is not None
        det.at, det.score = (30, 150, 60, 60), 0.15  # a different thing elsewhere, only a bit above the cut-off
        runs = t.info["runs"]
        poll_update(t, PEN_FRAME, lambda b: t.info["runs"] >= runs + 4)
        b = t.update(PEN_FRAME())
        assert b is not None and abs(centre(b)[0] - 154) < 10, f"hijacked by a weak detection: {b}"
        det.score = 0.6  # a convincing detection elsewhere does win
        b = poll_update(t, PEN_FRAME, lambda b: b is not None and centre(b)[0] < 100)
        assert b is not None and centre(b)[0] < 100
    finally:
        t.close()


def test_ai_sticky_acceptance_needs_a_similar_size():
    det = ScoredDetector(score=0.5)
    t = AiTracker(detector_factory=lambda: det)
    try:
        assert poll_update(t, PEN_FRAME, lambda b: b is not None) is not None
        det.at, det.score = (140, 80, 40, 80), 0.07  # right next to the pen but 7x its area, low score
        runs = t.info["runs"]
        poll_update(t, PEN_FRAME, lambda b: t.info["runs"] >= runs + 4)
        b = t.update(PEN_FRAME())
        assert b is not None and b.w < 20, f"a face-sized neighbour must not replace the pen: {b}"
        assert t._result is None or t._result[0].w < 20, "the detection itself must not have been accepted"
    finally:
        t.close()


# ---- no flip-flopping between the real target and an occasional false detection ----

class ScriptedDetector:
    """Returns the detections of the next step in `steps` on every call (the last step repeats)."""

    def __init__(self, steps):
        self.steps, self.i = steps, 0

    def detect(self, frame, classes):
        step = self.steps[min(self.i, len(self.steps) - 1)]
        self.i += 1
        return step


GREY = lambda: np.full((240, 320, 3), 110, np.uint8)  # noqa: E731  (no colour: the follower stays out of it)
REAL = Detection(100, 80, 24, 24, "eye", 0.9)  # the real eye
FALSE = Detection(220, 190, 24, 24, "eye", 0.6)  # a false 'face' on the torso, with its own 'eye'


def sample_centres(t, calls, pause=0.004):
    seen = []
    for _ in range(calls):
        b = t.update(GREY())
        if b is not None:
            seen.append(centre(b)[0])
        time.sleep(pause)
    return seen


def test_ai_does_not_flip_to_an_occasional_false_detection():
    pattern = [[REAL], [REAL], [FALSE], [REAL], [REAL], [FALSE], [REAL], [FALSE], [REAL], [REAL]] * 6
    det = ScriptedDetector(pattern)
    t = AiTracker(detector_factory=lambda: det)
    try:
        xs = sample_centres(t, 400)
        assert t.info["runs"] >= 30 and xs
        assert all(abs(x - 112) < 15 for x in xs), f"jumped to the false detection: {sorted(set(round(x) for x in xs))}"
    finally:
        t.close()


def test_ai_does_switch_when_the_new_detection_persists():
    det = ScriptedDetector([[REAL]] * 5 + [[FALSE]])  # the real one is gone for good
    t = AiTracker(detector_factory=lambda: det)
    try:
        xs = sample_centres(t, 300)
        assert abs(xs[0] - 112) < 15 and abs(xs[-1] - 232) < 15, "a persistent new detection must take over"
    finally:
        t.close()


def test_ai_two_eyes_with_equal_scores_do_not_alternate():
    left, right = Detection(100, 80, 20, 20, "eye", 0.9), Detection(150, 80, 20, 20, "eye", 0.9)
    det = ScriptedDetector([[left, right], [right, left]] * 30)  # the order changes every run
    t = AiTracker(detector_factory=lambda: det)
    try:
        xs = sample_centres(t, 300)
        assert t.info["runs"] >= 20
        assert max(xs) - min(xs) < 15, f"alternated between the two eyes: {sorted(set(round(x) for x in xs))}"
    finally:
        t.close()


# ---- the colour follower must not drag the target onto a big blob of the same colour ----

def eye_scene():
    """Grey noise; a small orange detail inside the 'eye' box at (100,80,14,14) and a big orange 'piece of
    clothing' of the same colour elsewhere."""
    rng = np.random.default_rng(3)
    frame = rng.integers(90, 130, (240, 320, 3), dtype=np.uint8)
    frame[..., 2] = frame[..., 1] = frame[..., 0]
    frame[84:90, 104:110] = (0, 128, 255)  # small saturated detail in the eye box
    frame[120:200, 200:260] = (0, 128, 255)  # clothing: 60 x 80, same colour
    return frame


EYE = Detection(100, 80, 14, 14, "eye", 0.9)
PEN_LIKE = Detection(100, 80, 14, 14, "pen", 0.5)


def run_and_sample(det, calls=250):
    t = AiTracker(detector_factory=lambda: ScriptedDetector([[det]]))
    try:
        frame = eye_scene()
        seen, shapes = [], []
        for _ in range(calls):
            b = t.update(frame)
            if b is not None:
                seen.append(b)
                shapes.append(t.shape)
            time.sleep(0.004)
        return seen, shapes
    finally:
        t.close()


def test_face_detections_are_never_followed_by_colour():
    seen, shapes = run_and_sample(EYE)
    assert seen, "nothing found"
    assert all(abs(centre(b)[0] - 107) < 3 and abs(centre(b)[1] - 87) < 3 for b in seen), \
        f"left the eye: {sorted({(round(centre(b)[0]), round(centre(b)[1])) for b in seen})}"
    assert all(s is None for s in shapes)  # the box itself is drawn; no colour outline for a face part


def test_colour_follower_cannot_jump_onto_a_much_bigger_blob():
    seen, _ = run_and_sample(PEN_LIKE)
    assert seen
    assert all(b.w * b.h < 4 * 14 * 14 * 4 for b in seen), \
        f"followed the big blob: {sorted({(round(b.w), round(b.h)) for b in seen})}"




def test_describe_models(tmp_path):
    from app.ai import describe_models

    assert "empty" in describe_models(tmp_path / "nope")
    (tmp_path / "a.pt").write_bytes(b"x" * 3_000_000)
    assert "a.pt (3 MB)" in describe_models(tmp_path)


@pytest.fixture(autouse=True)
def _low_cutoff(monkeypatch):
    """Most AI tests were written around a 0.10 cut-off; the real default is higher (YOLOX scores)."""
    monkeypatch.setattr(AiTracker, "min_score", 0.10)


def test_the_default_cutoff_suits_the_object_detector(monkeypatch):
    monkeypatch.undo()
    assert AiTracker.min_score == pytest.approx(0.35)


def test_ai_tracker_outlines_a_colourless_object_instead_of_its_box():
    def scene():
        img = np.full((240, 320, 3), 60, np.uint8)
        cv2.circle(img, (160, 120), 40, (235, 235, 235), -1)  # a white thing: no colour of its own to follow
        return img

    class Whole:
        def detect(self, frame, classes):
            return [Detection(label="cup", score=0.9, x=110, y=70, w=100, h=100)]

    t = AiTracker(detector_factory=Whole, prompt="cup")
    try:
        poll_update(t, scene, lambda b: b is not None and t.shape is not None)
        assert t.shape is not None and len(t.shape) >= 5, "an outline, not a 4-corner rectangle"
        area = cv2.contourArea(np.array(t.shape, np.int32))
        assert 0.5 * 100 * 100 * 0.785 < area < 0.95 * 100 * 100
    finally:
        t.close()
