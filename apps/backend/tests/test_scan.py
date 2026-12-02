import os
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.ai import MODELS_DIR, Detection
from app.capture import CaptureService
from app.detectors import RoutingDetector
from app.faces import YUNET_FILE, FaceDetector
from app.main import create_app
from app.robocop import SCAN_MAX_ITEMS, NoPictureError, RobocopService, VisibleCamera, merge_overlapping
from tests.test_api import FakeCamera as FakeThermal
from tests.test_robocop import StaticOrangeWebcam, wait_for

REFERENCE = Path(__file__).resolve().parents[3] / "reference"
MODEL_DIR = Path(os.environ.get("TARGETCAM_TEST_MODEL_DIR", MODELS_DIR))
needs_face_model = pytest.mark.skipif(not (MODEL_DIR / YUNET_FILE).exists(), reason="YuNet model not downloaded")


class FakeScanner:
    """Returns fixed detections and remembers what it was asked."""

    def __init__(self, found=(), warning=None, error=None):
        self.found, self.warning, self.error = list(found), warning, error
        self.calls = []

    def detect(self, frame, classes):
        self.calls.append((frame.copy(), list(classes)))
        if self.error:
            raise self.error
        return self.found


def streaming_service(scanner, mirror=False):
    svc = RobocopService(camera_factory=StaticOrangeWebcam, scanner=scanner, mirror=mirror)
    svc.start_camera(0)
    assert wait_for(lambda: svc.latest() is not None)
    return svc


FACE_A = Detection(100, 80, 40, 50, "face", 0.95)
FACE_B = Detection(220, 90, 30, 40, "face", 0.70)
CUP = Detection(10, 150, 30, 30, "cup", 0.40)


def test_scan_returns_everything_found_best_first():
    scanner = FakeScanner([FACE_B, CUP, FACE_A])
    svc = streaming_service(scanner)
    try:
        r = svc.scan("face, cup")
        assert [(i["label"], i["score"]) for i in r["items"]] == [("face", 0.95), ("face", 0.7), ("cup", 0.4)]
        assert (r["width"], r["height"]) == (320, 240) and r["words"] == ["face", "cup"] and r["note"] is None
        assert r["items"][0] == {"label": "face", "score": 0.95, "x": 100, "y": 80, "w": 40, "h": 50, "outline": None}  # faces: no outline
        assert scanner.calls[0][1] == ["face", "cup"] and scanner.calls[0][0].shape == (240, 320, 3)
    finally:
        svc.stop()


def test_scan_is_one_shot_and_starts_no_tracking():
    scanner = FakeScanner([FACE_A])
    svc = streaming_service(scanner)
    try:
        svc.scan("face")
        time.sleep(0.2)
        assert len(scanner.calls) == 1, "one scan = one detection run"
        assert svc.status()["target"] == "no_target" and svc.latest().box is None
        svc.scan("face")  # Rescan
        assert len(scanner.calls) == 2
    finally:
        svc.stop()


def test_scan_filters_weak_hits_drops_duplicates_and_caps_the_list():
    weak = Detection(5, 5, 20, 20, "cup", 0.05)
    twin = Detection(104, 82, 38, 48, "face", 0.60)  # the same face again, slightly shifted
    svc = streaming_service(FakeScanner([FACE_A, twin, weak, CUP]))
    try:
        assert [i["label"] for i in svc.scan("face, cup")["items"]] == ["face", "cup"]  # weak and twin gone
        assert len(svc.scan("face, cup", min_score=0.01)["items"]) == 3  # the weak cup is allowed in
    finally:
        svc.stop()
    many = [Detection(i * 22, 0, 20, 20, "face", 0.9 - i * 0.01) for i in range(20)]  # no overlaps
    svc = streaming_service(FakeScanner(many))
    try:
        assert len(svc.scan("face")["items"]) == SCAN_MAX_ITEMS
    finally:
        svc.stop()


def test_merge_overlapping_keeps_different_labels_that_overlap():
    a, b = Detection(0, 0, 50, 50, "face", 0.9), Detection(0, 0, 50, 50, "person", 0.8)
    assert {d.label for d in merge_overlapping([a, b])} == {"face", "person"}
    assert merge_overlapping([]) == []


def test_scan_reports_the_models_warning():
    svc = streaming_service(FakeScanner([FACE_A], warning="cup: the AI method needs ultralytics: pip install ultralytics"))
    try:
        assert "pip install ultralytics" in svc.scan("face, cup")["note"]
    finally:
        svc.stop()


def test_scan_validates_and_needs_a_picture():
    svc = RobocopService(camera_factory=StaticOrangeWebcam, scanner=FakeScanner())
    with pytest.raises(NoPictureError):
        svc.scan("face")  # no camera yet
    svc = streaming_service(FakeScanner())
    try:
        for bad in ("", "  ,  "):
            with pytest.raises(ValueError):
                svc.scan(bad)
    finally:
        svc.stop()


def test_scan_sees_the_picture_as_displayed_including_mirror():
    """Coordinates must match what the stream shows, so a mirrored picture is scanned mirrored."""
    plain, mirrored = FakeScanner(), FakeScanner()
    for scanner, mirror in ((plain, False), (mirrored, True)):
        svc = streaming_service(scanner, mirror=mirror)
        try:
            svc.scan("face")
        finally:
            svc.stop()

    def orange_columns(frame):  # StaticOrangeWebcam draws an orange pen at x 60..68
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        cols = np.where(((hsv[..., 0] > 5) & (hsv[..., 0] < 25) & (hsv[..., 1] > 150)).any(axis=0))[0]
        return int(cols.min()), int(cols.max())

    assert orange_columns(plain.calls[0][0]) == (60, 67)
    assert orange_columns(mirrored.calls[0][0]) == (320 - 68, 320 - 61)


def test_stopping_the_camera_forgets_the_picture():
    svc = streaming_service(FakeScanner())
    svc.stop()
    with pytest.raises(NoPictureError):
        svc.scan("face")


# ---- HTTP ----

def api_client(scanner, with_camera=True):
    thermal = CaptureService(camera_factory=FakeThermal)
    robo = RobocopService(camera_factory=StaticOrangeWebcam, scanner=scanner)
    return TestClient(create_app(thermal, robo)), robo


def test_api_scan():
    scanner = FakeScanner([FACE_A, CUP])
    client, robo = api_client(scanner)
    with client as c:
        assert c.post("/api/robocop/scan", json={"words": "face"}).status_code == 409  # no camera chosen yet
        c.post("/api/robocop/camera", json={"index": 0})
        assert wait_for(lambda: robo.latest() is not None)
        r = c.post("/api/robocop/scan", json={"words": "Face, cup"})
        assert r.status_code == 200
        body = r.json()
        assert [i["label"] for i in body["items"]] == ["face", "cup"] and body["words"] == ["face", "cup"]
        assert c.post("/api/robocop/scan", json={}).json()["words"] == ["face"]  # default word
        assert c.post("/api/robocop/scan", json={"words": "face", "min_score": 0.5}).json()["items"][0]["label"] == "face"
        assert [i["label"] for i in c.post("/api/robocop/scan", json={"words": "face", "min_score": 0.5}).json()["items"]] == ["face"]
        assert c.post("/api/robocop/scan", json={"words": ""}).status_code == 422
        assert c.post("/api/robocop/scan", json={"words": " , "}).status_code == 422
        assert c.post("/api/robocop/scan", json={"words": "face", "min_score": 2}).status_code == 422


def test_api_scan_explains_a_missing_model():
    client, robo = api_client(FakeScanner(error=ImportError("the AI method needs ultralytics: pip install ultralytics")))
    with client as c:
        c.post("/api/robocop/camera", json={"index": 0})
        assert wait_for(lambda: robo.latest() is not None)
        r = c.post("/api/robocop/scan", json={"words": "cup"})
        assert r.status_code == 503 and "pip install ultralytics" in r.json()["detail"]
    client, robo = api_client(FakeScanner(error=RuntimeError("could not download the face model (no network)")))
    with client as c:
        c.post("/api/robocop/camera", json={"index": 0})
        assert wait_for(lambda: robo.latest() is not None)
        assert c.post("/api/robocop/scan", json={"words": "face"}).status_code == 503


# ---- the real face model on a real picture ----

class ImageCamera(VisibleCamera):
    def __init__(self, index):
        super().__init__(index)
        self.image = cv2.imread(str(REFERENCE / "images.jpg"))

    def open(self):
        return self

    def close(self):
        pass

    def read(self):
        time.sleep(0.01)
        return self.image.copy()


@needs_face_model
def test_real_scan_finds_the_face_in_the_reference_picture():
    if cv2.imread(str(REFERENCE / "images.jpg")) is None:
        pytest.skip("reference picture missing")
    scanner = RoutingDetector(face_factory=lambda: FaceDetector(model_dir=MODEL_DIR))
    svc = RobocopService(camera_factory=ImageCamera, scanner=scanner)
    svc.start_camera(0)
    try:
        assert wait_for(lambda: svc.latest() is not None)
        r = svc.scan("face")
        assert (r["width"], r["height"]) == (450, 266)
        assert len(r["items"]) == 1
        f = r["items"][0]
        assert f["label"] == "face" and abs(f["x"] - 287) < 15 and abs(f["y"] - 115) < 15 and f["score"] > 0.5
    finally:
        svc.stop()
