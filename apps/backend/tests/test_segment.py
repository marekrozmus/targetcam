import numpy as np
import cv2
import pytest

from app.ai import Detection
from app.robocop import Box, RobocopService, SCAN_SEGMENT_ITEMS
from app.segment import MAX_POINTS, colour_outline, grabcut_outline, segment_outline
from tests.test_robocop import StaticOrangeWebcam, face_scene, wait_for
from tests.test_scan import FakeScanner, streaming_service

ORANGE = (0, 128, 255)  # BGR


def noise(size=(240, 320), lo=90, hi=130, seed=3):
    rng = np.random.default_rng(seed)
    g = rng.integers(lo, hi, size, dtype=np.uint8)
    return np.dstack([g, g, g])


def fill(points, size=(240, 320)):
    m = np.zeros(size, np.uint8)
    cv2.fillPoly(m, [np.array(points, np.int32)], 255)
    return m


def iou(points, truth):
    got = fill(points, truth.shape)
    inter = np.logical_and(got > 0, truth > 0).sum()
    union = np.logical_or(got > 0, truth > 0).sum()
    return inter / max(union, 1)


def tilted_pen(angle=30, centre=(150, 120), length=80, width=9):
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    half = np.array([[-length / 2, -width / 2], [length / 2, -width / 2], [length / 2, width / 2], [-length / 2, width / 2]])
    return [(int(centre[0] + x * c - y * s), int(centre[1] + x * s + y * c)) for x, y in half]


def box_around(points, margin=6):
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    return Box(min(xs) - margin, min(ys) - margin, max(xs) - min(xs) + 2 * margin, max(ys) - min(ys) + 2 * margin)


def test_colour_outline_follows_a_tilted_pen_not_its_rectangle():
    pen = tilted_pen()
    frame = noise()
    cv2.fillPoly(frame, [np.array(pen, np.int32)], ORANGE)
    box = box_around(pen)  # a tilted 80x9 pen has a loose box of about 75 x 50
    outline = colour_outline(frame, box)
    assert outline is not None and len(outline) >= 3
    assert iou(outline, fill(pen)) > 0.75, "the outline must be the pen, not the box"
    area = cv2.contourArea(np.array(outline, np.int32))
    assert area < 0.4 * box.w * box.h, "much smaller than the rectangle that came with it"
    assert segment_outline(frame, box) == outline  # colour is tried first


def test_pen_in_front_of_a_skin_coloured_area_is_cut_out_alone():
    frame = face_scene(150, 70)  # a big skin-coloured area with a thin orange pen (150..158 x 70..130) in front
    pen = [(150, 70), (158, 70), (158, 130), (150, 130)]
    outline = segment_outline(frame, Box(135, 60, 40, 80))  # the box holds the pen AND a lot of skin
    assert outline is not None
    assert iou(outline, fill(pen)) > 0.6, "the skin must not be part of the object"


def test_grabcut_cuts_out_an_object_without_a_colour_of_its_own():
    frame = noise(lo=170, hi=210)  # light, noisy background
    truth = np.zeros((240, 320), np.uint8)
    cv2.ellipse(truth, (160, 120), (45, 30), 20, 0, 360, 255, -1)
    ellipse = noise(lo=40, hi=70, seed=9)  # a dark grey object: no saturated colour at all
    frame[truth > 0] = ellipse[truth > 0]
    box = Box(105, 75, 110, 90)  # a bit loose around the ellipse
    assert colour_outline(frame, box) is None, "nothing here has a colour"
    outline = grabcut_outline(frame, box)
    assert outline is not None and iou(outline, truth) > 0.7
    assert segment_outline(frame, box) is not None  # falls back to GrabCut


def test_no_outline_when_there_is_nothing_to_cut_out():
    flat = np.full((240, 320, 3), 120, np.uint8)
    assert segment_outline(flat, Box(100, 80, 80, 60)) is None  # a plain region: no object, no outline
    frame = noise()
    for box in (Box(0, 0, 3, 3), Box(318, 238, 40, 40), Box(-50, -50, 20, 20), Box(10, 10, 0, 10)):
        assert segment_outline(frame, box) is None  # tiny, partly outside, nowhere, empty: no crash, no outline
    whole = Box(0, 0, 320, 240)  # a box that is the whole picture: no background to compare with
    assert grabcut_outline(noise(), whole) is None


def test_outline_has_a_bounded_number_of_points():
    frame = noise()
    rng = np.random.default_rng(2)
    angles = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    radius = 40 + rng.normal(0, 2.5, 400)  # a very ragged blob
    pts = np.stack([160 + radius * np.cos(angles), 120 + radius * np.sin(angles)], axis=1).astype(np.int32)
    cv2.fillPoly(frame, [pts], ORANGE)
    outline = segment_outline(frame, Box(110, 70, 100, 100))
    assert outline is not None and 3 <= len(outline) <= MAX_POINTS


# ---- in the scan ----

def test_scan_adds_outlines_for_objects_but_not_for_faces():
    found = [Detection(55, 95, 18, 70, "pen", 0.8), Detection(150, 40, 40, 50, "face", 0.95)]
    svc = streaming_service(FakeScanner(found))  # StaticOrangeWebcam: an orange pen at x 60..68, y 100..160
    try:
        items = {i["label"]: i for i in svc.scan("pen, face")["items"]}
        assert items["face"]["outline"] is None
        outline = items["pen"]["outline"]
        assert outline and all(len(p) == 2 for p in outline)
        pen = [(60, 100), (67, 100), (67, 159), (60, 159)]
        assert iou([tuple(p) for p in outline], fill(pen)) > 0.6
    finally:
        svc.stop()


def test_a_failing_cut_out_never_fails_the_scan_and_only_the_best_items_get_one():
    calls = []

    def boom(frame, box):
        calls.append(box)
        raise RuntimeError("segmentation exploded")

    many = [Detection(i * 30, 10, 25, 25, "cup", 0.9 - i * 0.01) for i in range(10)]
    svc = RobocopService(camera_factory=StaticOrangeWebcam, scanner=FakeScanner(many), segmenter=boom)
    svc.start_camera(0)
    try:
        assert wait_for(lambda: svc.latest() is not None)
        items = svc.scan("cup")["items"]
        assert len(items) == 10 and all(i["outline"] is None for i in items)
        assert len(calls) == SCAN_SEGMENT_ITEMS, "only the best few are cut out (each costs time)"
    finally:
        svc.stop()
