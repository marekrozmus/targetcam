import os
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.ai import MODELS_DIR, Detection
from app.detectors import RoutingDetector
from app.faces import (
    MIN_MODEL_BYTES, YUNET_FILE, YUNET_URL, FaceDetector, download_file, merge_faces, plausible, rows_to_detections,
)
from app.robocop import AiTracker

REFERENCE = Path(__file__).resolve().parents[3] / "reference"
MODEL_DIR = Path(os.environ.get("TARGETCAM_TEST_MODEL_DIR", MODELS_DIR))
needs_model = pytest.mark.skipif(not (MODEL_DIR / YUNET_FILE).exists(), reason="YuNet model not downloaded")


def row(x, y, w, h, eyes=((0, 0), (0, 0)), score=0.9):
    """A YuNet output row: box, 5 landmarks (right eye, left eye, nose, mouth x2), score."""
    lm = [*eyes[0], *eyes[1], 0, 0, 0, 0, 0, 0]
    return np.array([x, y, w, h, *lm, score], np.float32)


# ---- download ----

class FakeResponse:
    def __init__(self, data):
        self.data = data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def read(self, n=-1):
        chunk, self.data = (self.data, b"") if n < 0 else (self.data[:n], self.data[n:])
        return chunk


def test_download_writes_file_atomically(tmp_path):
    seen = {}

    def opener(url, timeout):
        seen["url"] = getattr(url, "full_url", url)
        return FakeResponse(b"x" * (MIN_MODEL_BYTES + 5))

    dest = tmp_path / "models" / "m.onnx"
    download_file("https://example.test/m.onnx", dest, opener=opener)
    assert dest.stat().st_size == MIN_MODEL_BYTES + 5 and seen["url"] == "https://example.test/m.onnx"
    assert not list(dest.parent.glob("*.part"))


def test_download_failures_explain_how_to_do_it_by_hand(tmp_path):
    dest = tmp_path / "m.onnx"
    with pytest.raises(RuntimeError, match="m.onnx") as small:
        download_file("https://example.test/m.onnx", dest, opener=lambda u, timeout: FakeResponse(b"<html>404"))
    assert "https://example.test/m.onnx" in str(small.value)

    def broken(url, timeout):
        raise OSError("no network")

    with pytest.raises(RuntimeError, match="no network"):
        download_file("https://example.test/m.onnx", dest, opener=broken)
    assert not dest.exists() and not list(tmp_path.glob("*.part"))


def test_model_is_downloaded_once(tmp_path):
    calls = []
    fd = FaceDetector(model_dir=tmp_path, downloader=lambda url, dest: (calls.append((url, dest)), dest.write_bytes(b"x")))
    assert fd._model_path() == tmp_path / YUNET_FILE
    assert fd._model_path() == tmp_path / YUNET_FILE
    assert calls == [(YUNET_URL, tmp_path / YUNET_FILE)]
    again = FaceDetector(model_dir=tmp_path, downloader=lambda *a: pytest.fail("must not download again"))
    again._model_path()  # the file is already there


# ---- geometry (no model needed) ----

def test_rows_to_detections_face_eye_head():
    r = row(100, 100, 60, 80, eyes=((115, 125), (145, 125)), score=0.8)
    face = rows_to_detections(np.array([r]), {"face"}, 640, 480)
    assert [(d.label, d.x, d.y, d.w, d.h) for d in face] == [("face", 100, 100, 60, 80)] and face[0].score == pytest.approx(0.8)

    eyes = rows_to_detections(np.array([r]), {"eye"}, 640, 480)
    assert [d.label for d in eyes] == ["eye", "eye"]
    centres = sorted((d.x + d.w / 2, d.y + d.h / 2) for d in eyes)
    assert centres == [(115, 125), (145, 125)] and eyes[0].w == pytest.approx(0.22 * 60) and eyes[0].w >= 6

    head = rows_to_detections(np.array([r]), {"head"}, 640, 480)[0]
    assert head.label == "head" and head.y < 100 - 20 and head.x < 100 and head.w > 60 and head.h > 80

    both = rows_to_detections(np.array([r]), {"face", "eye"}, 640, 480)
    assert sorted(d.label for d in both) == ["eye", "eye", "face"]
    assert rows_to_detections(np.zeros((0, 15), np.float32), {"face"}, 640, 480) == []


def test_head_box_is_clipped_to_the_frame():
    near_top = rows_to_detections(np.array([row(10, 5, 60, 80)]), {"head"}, 100, 120)[0]
    assert near_top.x >= 0 and near_top.y >= 0
    assert near_top.x + near_top.w <= 100 and near_top.y + near_top.h <= 120


def test_merge_faces_keeps_best_of_overlapping_scales():
    same_a, same_b = row(100, 100, 60, 80, score=0.6), row(102, 101, 58, 79, score=0.9)  # one face, two scales
    other = row(400, 50, 40, 50, score=0.7)
    merged = merge_faces([same_a, same_b, other])
    assert len(merged) == 2
    assert sorted(round(float(m[14]), 2) for m in merged) == [0.7, 0.9]
    assert merge_faces([]).shape == (0, 15)
    assert len(merge_faces([same_a])) == 1


# ---- the real YuNet model on the reference pictures ----

@needs_model
def test_real_model_finds_face_and_eyes_in_reference_picture():
    img = cv2.imread(str(REFERENCE / "images.jpg"))
    if img is None:
        pytest.skip("reference picture missing")
    fd = FaceDetector(model_dir=MODEL_DIR)
    found = fd.detect(img, {"face", "eye"})
    faces = [d for d in found if d.label == "face"]
    eyes = [d for d in found if d.label == "eye"]
    assert len(faces) == 1 and len(eyes) == 2
    f = faces[0]
    assert abs(f.x - 287) < 15 and abs(f.y - 115) < 15 and 50 < f.w < 80  # the man with glasses
    for e in eyes:  # both eyes lie inside the face, in its upper half
        cx, cy = e.x + e.w / 2, e.y + e.h / 2
        assert f.x < cx < f.x + f.w and f.y < cy < f.y + f.h * 0.6


@needs_model
def test_real_model_also_finds_a_face_that_fills_the_frame():
    img = cv2.imread(str(REFERENCE / "Prime_Directives.webp"))
    if img is None:
        pytest.skip("reference picture missing or webp unsupported")
    faces = [d for d in FaceDetector(model_dir=MODEL_DIR).detect(img, {"face"}) if d.label == "face"]
    assert any(d.w > 250 for d in faces), "the huge close-up face needs the smaller scales"
    assert len(faces) >= 2  # and the small faces in the background are still found


# ---- routing ----

class Recorder:
    def __init__(self, result=(), error=None):
        self.calls, self.result, self.error = [], list(result), error

    def detect(self, frame, classes):
        self.calls.append(classes)
        if self.error:
            raise self.error
        return self.result


FRAME = np.zeros((48, 64, 3), np.uint8)


def test_routing_sends_each_word_to_the_right_model():
    face = Recorder([Detection(1, 2, 3, 4, "face", 0.9)])
    objects = Recorder([Detection(5, 6, 7, 8, "cup", 0.6)])
    rd = RoutingDetector(face_factory=lambda: face, objects_factory=lambda: objects)
    found = rd.detect(FRAME, ["face", "cup", "eyes", "mug"])
    assert face.calls == [{"eye", "face"}] and objects.calls == [["cup", "mug"]]
    assert {d.label for d in found} == {"face", "cup"} and rd.warning is None


def test_routing_only_builds_the_models_it_needs():
    def boom():
        raise AssertionError("must not be created")

    face = Recorder()
    RoutingDetector(face_factory=lambda: face, objects_factory=boom).detect(FRAME, ["head"])
    assert face.calls == [{"head"}]
    objects = Recorder()
    RoutingDetector(face_factory=boom, objects_factory=lambda: objects).detect(FRAME, ["phone"])
    assert objects.calls == [["phone"]]
    RoutingDetector(face_factory=boom, objects_factory=boom).detect(FRAME, ["pen"])  # nothing to run at all


def test_routing_explains_words_it_cannot_find():
    rd = RoutingDetector(face_factory=lambda: Recorder(), objects_factory=lambda: Recorder())
    assert rd.detect(FRAME, ["pen"]) == []
    assert "pen" in rd.warning and "Auto method" in rd.warning
    rd.detect(FRAME, ["giraffe"])
    assert "giraffe" in rd.warning and "not in the list" in rd.warning and "cup" in rd.warning
    rd.detect(FRAME, ["face"])
    assert rd.warning is None


def test_tracker_shows_the_routing_warning_while_still_tracking():
    class Warned:
        warning = "pen: a pen is too thin for the detector. Use the Auto method"

        def detect(self, frame, classes):
            return [Detection(10, 10, 20, 30, "face", 0.9)]

    t = AiTracker(detector_factory=Warned, prompt="face, pen")
    try:
        end = time.time() + 5
        box = None
        while time.time() < end and box is None:
            box = t.update(np.zeros((120, 160, 3), np.uint8))
            time.sleep(0.01)
        assert box is not None and "Auto method" in (t.note or "")
        assert t.detail == "face, pen"
    finally:
        t.close()


# ---- plausibility: false 'faces' on a torso or clothes are dropped ----

def face_row(x=100, y=100, w=60, h=80, eye_dy=0.0, **over):
    """A realistic YuNet row: eyes level in the upper part, nose lower, mouth lowest."""
    pts = {
        "reye": (x + 0.3 * w, y + 0.38 * h), "leye": (x + 0.7 * w, y + 0.38 * h + eye_dy),
        "nose": (x + 0.5 * w, y + 0.6 * h), "mr": (x + 0.35 * w, y + 0.78 * h), "ml": (x + 0.65 * w, y + 0.78 * h),
    }
    pts.update(over)
    flat = [c for k in ("reye", "leye", "nose", "mr", "ml") for c in pts[k]]
    return np.array([x, y, w, h, *flat, 0.9], np.float32)


def test_plausible_accepts_a_normal_and_a_tilted_face():
    assert plausible(face_row())
    assert plausible(face_row(eye_dy=0.3 * 0.4 * 60))  # about 17 degrees of head tilt
    assert plausible(face_row(w=350, h=490, x=330, y=30))  # a face that fills the frame


@pytest.mark.parametrize("what,row_", [
    ("flat box (a stripe of clothing)", face_row(w=100, h=40)),
    ("very tall box", face_row(w=40, h=120)),
    ("eyes at the bottom of the box", face_row(reye=(118, 170), leye=(142, 170))),
    ("eyes far too close together", face_row(reye=(128, 138), leye=(132, 138))),
    ("eyes far too wide apart", face_row(reye=(90, 138), leye=(170, 138))),
    ("eyes not level", face_row(eye_dy=40)),
    ("nose above the eyes", face_row(nose=(130, 120))),
    ("mouth above the nose", face_row(mr=(118, 140), ml=(142, 140))),
])
def test_plausible_rejects_false_faces(what, row_):
    assert not plausible(row_), what


def test_false_face_rows_never_reach_the_detections(monkeypatch):
    import app.faces as faces_mod

    class Net:
        def __init__(self, rows):
            self.rows = rows

        def setInputSize(self, size):
            pass

        def detect(self, img):
            return 1, np.array(self.rows, np.float32)

    good, torso = face_row(), face_row(x=300, y=300, w=100, h=40)  # the second is a flat stripe
    fd = FaceDetector(model_dir=Path("."))
    monkeypatch.setattr(fd, "_net", lambda scale, w, h: Net([good, torso]) if scale == 1.0 else Net([]))
    found = fd.detect(np.zeros((480, 640, 3), np.uint8), {"face"})
    assert [(d.x, d.y) for d in found] == [(100.0, 100.0)]
