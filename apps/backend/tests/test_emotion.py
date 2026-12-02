import os
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.ai import MODELS_DIR, Detection
from app.capture import CaptureService
from app.emotion import (
    EMOTION_FILE, EMOTION_URL, FACE_MARGIN, LABELS, Calibration, EmotionAdjuster, EmotionClassifier, EmotionSmoother,
)
from app.faces import FaceDetector
from app.main import create_app
from app.robocop import AiTracker, Box, RobocopService
from tests.test_api import FakeCamera as FakeThermal
from tests.test_robocop import ScoredDetector, StaticOrangeWebcam, wait_for

REFERENCE = Path(__file__).resolve().parents[3] / "reference"
MODEL_DIR = Path(os.environ.get("TARGETCAM_TEST_MODEL_DIR", MODELS_DIR))
needs_models = pytest.mark.skipif(
    not ((MODEL_DIR / EMOTION_FILE).exists() and (MODEL_DIR / "face_detection_yunet_2023mar.onnx").exists()),
    reason="emotion/face models not downloaded",
)


class FakeNet:
    """Stands in for the ONNX network; remembers its input and returns fixed logits."""

    def __init__(self, logits):
        self.logits, self.inputs = np.array([logits], np.float32), []

    def setInput(self, blob):
        self.inputs.append(blob)

    def forward(self):
        return self.logits


HAPPY_LOGITS = [0, 5, 0, 0, 0, 0, 0, 0]  # FER+ order: neutral, happiness, ...


def ready_classifier(tmp_path, logits=HAPPY_LOGITS):
    net = FakeNet(logits)
    (tmp_path / EMOTION_FILE).write_bytes(b"x")
    c = EmotionClassifier(model_dir=tmp_path, downloader=lambda *a: pytest.fail("no download"), net_factory=lambda p: net)
    c.start_loading()
    assert wait_for(lambda: c.ready)
    return c, net


# ---- classifier ----

def test_classify_preprocessing_and_labels(tmp_path):
    c, net = ready_classifier(tmp_path)
    frame = np.full((200, 300, 3), 200, np.uint8)  # bright, so a /255 mistake would be obvious
    scores = c.classify(frame, Box(100, 50, 80, 100))
    blob = net.inputs[0]
    assert blob.shape == (1, 1, 64, 64) and blob.dtype == np.float32
    assert blob.max() > 100, "the model wants raw 0..255 values, not 0..1"
    assert list(scores) == LABELS == ["neutral", "happy", "surprised", "sad", "angry", "disgusted", "scared", "smirking"]
    assert sum(scores.values()) == pytest.approx(1.0) and max(scores, key=scores.get) == "happy"


def test_classify_crops_the_face_with_a_margin_and_stays_inside_the_frame(tmp_path):
    c, net = ready_classifier(tmp_path)
    frame = np.zeros((200, 300, 3), np.uint8)
    frame[:, :, :] = 10
    frame[40:160, 90:210] = 250  # a bright 120x120 square; the face box is inside it
    c.classify(frame, Box(100, 50, 100, 100))  # box 100..200 x 50..150, margin 10 px: 90..210 x 40..160 = the square
    assert net.inputs[0].min() > 200  # crop is exactly the bright square (margin kept, nothing outside it)
    assert FACE_MARGIN == 0.1
    assert c.classify(frame, Box(298, 198, 40, 40)) is None  # only a 6 px sliver is inside the frame: too small
    assert c.classify(frame, Box(-500, -500, 50, 50)) is None  # nowhere near the frame
    c.classify(frame, Box(-20, -20, 100, 100))  # partly outside: clipped, no crash
    c.classify(frame, Box(250, 150, 100, 100))


def test_classify_before_the_model_is_loaded_returns_nothing(tmp_path):
    c = EmotionClassifier(model_dir=tmp_path, downloader=lambda *a: None, net_factory=lambda p: None)
    assert c.classify(np.zeros((100, 100, 3), np.uint8), Box(10, 10, 50, 50)) is None and not c.ready


def test_model_is_downloaded_once_in_the_background(tmp_path):
    calls = []
    gate = {"open": False}

    def downloader(url, dest):
        calls.append((url, dest))
        while not gate["open"]:
            time.sleep(0.01)
        dest.write_bytes(b"x")

    c = EmotionClassifier(model_dir=tmp_path, downloader=downloader, net_factory=lambda p: FakeNet(HAPPY_LOGITS))
    t0 = time.time()
    c.start_loading()
    c.start_loading()  # idempotent while loading
    assert time.time() - t0 < 0.5 and c.loading and not c.ready  # returns at once: the video must not wait
    gate["open"] = True
    assert wait_for(lambda: c.ready)
    c.start_loading()
    assert calls == [(EMOTION_URL, tmp_path / EMOTION_FILE)]


def test_download_failure_is_reported_and_retried(tmp_path):
    attempts = {"n": 0}

    def downloader(url, dest):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("could not download emotion-ferplus-8.onnx (no network)\nsecond line")
        dest.write_bytes(b"x")

    c = EmotionClassifier(model_dir=tmp_path, downloader=downloader, net_factory=lambda p: FakeNet(HAPPY_LOGITS))
    c.start_loading()
    assert wait_for(lambda: c.error is not None and not c.loading)
    assert c.error == "could not download emotion-ferplus-8.onnx (no network)" and not c.ready
    c.start_loading()  # straight away: still waiting out the retry delay, no new attempt
    assert attempts["n"] == 1 and not c.loading
    c._retry_at = 0.0  # the delay is over
    c.start_loading()  # the next request tries again
    assert wait_for(lambda: c.ready) and c.error is None


# ---- smoothing ----

def test_smoother_averages_and_resets():
    s = EmotionSmoother(weight=0.5)
    first = s.update({"happy": 1.0, "sad": 0.0})
    assert first["label"] == "happy" and first["score"] == 1.0
    second = s.update({"happy": 0.0, "sad": 1.0})  # one odd frame does not flip the label at once
    assert second["scores"] == {"happy": 0.5, "sad": 0.5}
    third = s.update({"happy": 0.0, "sad": 1.0})
    assert third["label"] == "sad" and third["score"] == pytest.approx(0.75)
    s.reset()
    assert s.update({"happy": 0.0, "sad": 1.0})["label"] == "sad"


# ---- in the service ----

class FakeEmotion:
    """A classifier that is always ready and always says 'happy' (or is not ready yet)."""

    def __init__(self, ready=True, error=None):
        self.ready, self.error, self.loading = ready, error, False
        self.starts, self.seen = 0, []

    def start_loading(self):
        self.starts += 1

    def classify(self, frame, box):
        self.seen.append(box)
        return {label: (0.8 if label == "happy" else 0.2 / 7) for label in LABELS}


def face_service(emotion, prompt="face"):
    det = ScoredDetector(score=0.9, at=(150, 90, 40, 60))
    svc = RobocopService(
        camera_factory=StaticOrangeWebcam,
        tracker_factories={"ai": lambda: AiTracker(detector_factory=lambda: det, prompt=prompt)},
        emotion_classifier=emotion,
    )
    return svc


def test_service_reads_the_expression_of_a_face_target():
    emo = FakeEmotion()
    svc = face_service(emo)
    try:
        assert svc.status()["emotion"] == {
            "enabled": False, "ready": True, "error": None,
            "sensitivity": 2.5, "calibrated": False, "calibrating": False,
        }
        svc.start_camera(0)
        assert wait_for(lambda: svc.latest() is not None and svc.latest().state == "locked")
        assert svc.latest().emotion is None and not emo.seen  # off: nothing is computed
        svc.enable_emotion(True)
        assert svc.status()["emotion"]["enabled"] is True and emo.starts >= 1
        assert wait_for(lambda: svc.latest().emotion is not None)
        e = svc.latest().emotion
        assert e["label"] == "happy" and e["score"] > 0.7 and set(e["scores"]) == set(LABELS)
        assert emo.seen and abs(emo.seen[-1].x - 150) < 3  # it was given the tracked face box
        svc.enable_emotion(False)
        assert wait_for(lambda: svc.latest().emotion is None)
    finally:
        svc.stop()


def test_service_ignores_targets_that_are_not_faces():
    emo = FakeEmotion()
    svc = face_service(emo, prompt="pen")  # the detector reports "pen"
    try:
        svc.start_camera(0)
        assert wait_for(lambda: svc.latest() is not None and svc.latest().state == "locked")
        svc._emotion_enabled = True  # as if switched on, but without changing the prompt
        time.sleep(0.3)
        assert svc.latest().emotion is None and not emo.seen
    finally:
        svc.stop()


def test_turning_emotion_on_selects_the_ai_method_looking_for_a_face():
    emo = FakeEmotion()
    det = ScoredDetector(score=0.9)
    svc = RobocopService(
        camera_factory=StaticOrangeWebcam,
        tracker_factories={"color": __import__("app.robocop", fromlist=["ColorTracker"]).ColorTracker,
                           "ai": lambda: AiTracker(detector_factory=lambda: det, prompt="pen")},
        emotion_classifier=emo,
    )
    assert svc.status()["method"] == "color"
    svc.enable_emotion(True)
    s = svc.status()
    assert s["method"] == "ai" and s["prompt"] == "face" and emo.starts == 1


def test_status_explains_a_model_that_is_not_ready():
    emo = FakeEmotion(ready=False, error="could not download emotion-ferplus-8.onnx (no network)")
    svc = face_service(emo)
    try:
        svc.start_camera(0)
        assert wait_for(lambda: svc.latest() is not None and svc.latest().state == "locked")
        svc.enable_emotion(True)
        assert wait_for(lambda: "no network" in (svc.status()["note"] or ""))
        assert svc.status()["emotion"]["error"] and svc.latest().emotion is None
    finally:
        svc.stop()


def test_api_emotion_switch():
    thermal = CaptureService(camera_factory=FakeThermal)
    robo = RobocopService(camera_factory=StaticOrangeWebcam, emotion_classifier=FakeEmotion(ready=False))
    with TestClient(create_app(thermal, robo)) as c:
        s = c.post("/api/robocop/emotion", json={"enabled": True}).json()
        assert s["emotion"]["enabled"] is True and s["method"] == "ai" and s["prompt"] == "face"
        assert c.post("/api/robocop/emotion", json={"enabled": "maybe"}).status_code == 422
        assert c.post("/api/robocop/emotion", json={"enabled": False}).json()["emotion"]["enabled"] is False


# ---- the real model ----

@needs_models
def test_real_model_gives_different_sensible_answers_for_different_faces():
    fd = FaceDetector(model_dir=MODEL_DIR)
    c = EmotionClassifier(model_dir=MODEL_DIR)
    c.start_loading()
    assert wait_for(lambda: c.ready, 20), c.error
    out = {}
    for name in ("images.jpg", "Prime_Directives.webp"):
        img = cv2.imread(str(REFERENCE / name))
        if img is None:
            pytest.skip("reference picture missing")
        face = max((d for d in fd.detect(img, {"face"}) if d.label == "face"), key=lambda d: d.w * d.h)
        out[name] = c.classify(img, Box(face.x, face.y, face.w, face.h))
    for scores in out.values():
        assert set(scores) == set(LABELS) and sum(scores.values()) == pytest.approx(1.0)
    assert max(out["images.jpg"], key=out["images.jpg"].get) == "neutral"  # a calm, expressionless face
    # the wide-eyed close-up reads differently (and more surprised) than the calm one: the input is not collapsed
    assert out["Prime_Directives.webp"]["surprised"] > out["images.jpg"]["surprised"] + 0.1


# ---- making sad (and the others) detectable: sensitivity and the resting-face baseline ----

def probs(**over):
    """Model output: mostly neutral unless given; the rest is spread evenly."""
    p = {k: 0.0 for k in LABELS}
    p.update(over)
    rest = (1.0 - sum(p.values())) / max(1, sum(1 for v in p.values() if v == 0.0))
    return {k: (v if v else rest) for k, v in p.items()}


def test_sensitivity_lets_a_weak_sad_beat_a_dominant_neutral():
    weak_sad = probs(neutral=0.55, sad=0.25, happy=0.05)  # the model's usual "sad" face: neutral still way ahead
    assert EmotionAdjuster(sensitivity=1.0).apply(weak_sad)["label"] == "neutral"  # the model as it is
    assert EmotionAdjuster(sensitivity=2.5).apply(weak_sad)["label"] == "sad"
    calm = probs(neutral=0.85, sad=0.04)
    assert EmotionAdjuster(sensitivity=2.5).apply(calm)["label"] == "neutral"  # but a calm face stays calm
    out = EmotionAdjuster(2.5).apply(weak_sad)
    assert out["raw"]["neutral"] == pytest.approx(0.55, abs=0.01) and out["calibrated"] is False
    assert sum(out["scores"].values()) == pytest.approx(1.0, abs=0.01)


def test_sensitivity_is_validated():
    a = EmotionAdjuster()
    a.set_sensitivity(1.0)
    a.set_sensitivity(8.0)
    for bad in (0.5, 9, -1):
        with pytest.raises(ValueError):
            a.set_sensitivity(bad)


def test_baseline_compares_with_the_resting_face():
    # this person's resting face reads "neutral 0.80, sad 0.10" because of the model's bias, and never happy
    rest = probs(neutral=0.80, sad=0.10, happy=0.02)
    a = EmotionAdjuster(sensitivity=2.5)
    a.baseline = rest
    at_rest = a.apply(rest)
    assert at_rest["label"] == "neutral" and at_rest["score"] > 0.9 and at_rest["calibrated"] is True
    # without the baseline the resting "sad 0.10" would already be a candidate; with it, only a RISE counts
    still_rest = a.apply(probs(neutral=0.78, sad=0.12, happy=0.02))
    assert still_rest["label"] == "neutral"
    sad_now = a.apply(probs(neutral=0.45, sad=0.40, happy=0.01))  # sad up 4x, neutral down
    assert sad_now["label"] == "sad" and 0.3 < sad_now["score"] <= 1.0
    assert sad_now["scores"]["neutral"] < at_rest["scores"]["neutral"]
    happy_now = a.apply(probs(neutral=0.4, happy=0.5, sad=0.05))
    assert happy_now["label"] == "happy" and happy_now["score"] == 1.0  # 25x its resting level: bar full


def test_baseline_sensitivity_changes_how_big_a_rise_is_needed():
    rest = probs(neutral=0.8, sad=0.05)
    mild = probs(neutral=0.7, sad=0.10)  # sad doubled
    low, high = EmotionAdjuster(sensitivity=1.0), EmotionAdjuster(sensitivity=6.0)
    low.baseline = high.baseline = rest
    assert low.apply(mild)["label"] == "neutral" and high.apply(mild)["label"] == "sad"


def test_calibration_averages_the_resting_face():
    c = Calibration(frames=3)
    for n in (0.6, 0.8, 1.0):
        assert not c.done
        c.add({"neutral": n, "sad": 1 - n})
    assert c.done and c.baseline() == pytest.approx({"neutral": 0.8, "sad": 0.2})


def test_service_calibrates_then_reports_deviation():
    class Scripted(FakeEmotion):
        def __init__(self):
            super().__init__()
            self.mode = "rest"

        def classify(self, frame, box):
            if self.mode == "rest":
                return probs(neutral=0.8, sad=0.1)
            return probs(neutral=0.4, sad=0.45)

    emo = Scripted()
    svc = face_service(emo)
    try:
        svc.start_camera(0)
        assert wait_for(lambda: svc.latest() is not None and svc.latest().state == "locked")
        svc.enable_emotion(True)
        assert wait_for(lambda: svc.latest().emotion is not None)
        assert svc.status()["emotion"]["calibrated"] is False
        svc.calibrate_emotion()
        assert svc.status()["emotion"]["calibrating"] is True
        assert wait_for(lambda: svc.status()["emotion"]["calibrated"], 10)
        assert svc.status()["emotion"]["calibrating"] is False and svc.status()["note"] is None
        assert wait_for(lambda: svc.latest().emotion["calibrated"] and svc.latest().emotion["label"] == "neutral")
        emo.mode = "sad"
        assert wait_for(lambda: svc.latest().emotion["label"] == "sad", 10)  # the same sad that the model alone hides
        svc.clear_emotion_calibration()
        assert svc.status()["emotion"]["calibrated"] is False
    finally:
        svc.stop()


def test_api_emotion_sensitivity_and_calibration():
    thermal = CaptureService(camera_factory=FakeThermal)
    robo = RobocopService(camera_factory=StaticOrangeWebcam, emotion_classifier=FakeEmotion())
    with TestClient(create_app(thermal, robo)) as c:
        s = c.post("/api/robocop/emotion", json={"sensitivity": 4.0}).json()
        assert s["emotion"]["sensitivity"] == 4.0 and s["emotion"]["enabled"] is False  # enabled untouched
        assert c.post("/api/robocop/emotion", json={"sensitivity": 20}).status_code == 422
        assert c.post("/api/robocop/emotion", json={"sensitivity": 0.2}).status_code == 422
        assert c.post("/api/robocop/emotion/calibrate").json()["emotion"]["calibrating"] is True
        cleared = c.delete("/api/robocop/emotion/calibrate").json()
        assert cleared["emotion"]["calibrating"] is False and cleared["emotion"]["calibrated"] is False
        assert c.post("/api/robocop/emotion", json={"enabled": True}).json()["emotion"]["enabled"] is True
