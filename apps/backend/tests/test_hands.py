"""Hand detection: joints -> silhouette, the detector with a fake finder (no mediapipe needed), routing and scanning."""
import numpy as np
import pytest

from app.ai import Detection
from app.detectors import RoutingDetector
from app.hands import HAND_WORDS, HandDetector, hand_outline

FRAME = np.zeros((480, 640, 3), np.uint8)


def thumbs_up_joints(cx: float = 300, cy: float = 300, s: float = 100) -> np.ndarray:
    """21 joints of a fist with the thumb pointing straight up (y grows downwards), `s` = wrist to middle knuckle."""
    j = np.zeros((21, 2), np.float32)
    j[0] = (cx, cy + 0.5 * s)  # wrist
    j[1], j[2], j[3], j[4] = (cx - 0.4 * s, cy + 0.2 * s), (cx - 0.55 * s, cy - 0.1 * s), (cx - 0.6 * s, cy - 0.5 * s), (cx - 0.6 * s, cy - 0.9 * s)  # thumb up
    for finger, x in zip(range(4), (-0.2, 0.0, 0.2, 0.4)):  # four curled fingers: base knuckle, then back towards the palm
        b = 5 + finger * 4
        j[b] = (cx + x * s, cy - 0.1 * s)
        j[b + 1] = (cx + x * s + 0.1 * s, cy - 0.15 * s)
        j[b + 2] = (cx + x * s + 0.1 * s, cy + 0.1 * s)
        j[b + 3] = (cx + x * s, cy + 0.15 * s)
    return j


def test_outline_wraps_the_joints_and_shows_the_thumb():
    joints = thumbs_up_joints()
    outline = hand_outline(joints)
    assert outline is not None and 4 <= len(outline) <= 60
    xs, ys = [p[0] for p in outline], [p[1] for p in outline]
    assert min(ys) < joints[:, 1].min() + 5, "the thumb tip is inside the outline"
    assert min(xs) < joints[:, 0].min() and max(xs) > joints[:, 0].max(), "the skin is wider than the joints"
    assert max(ys) > joints[:, 1].max()


def test_outline_of_a_hand_moved_elsewhere_moves_with_it():
    a, b = hand_outline(thumbs_up_joints(300, 300)), hand_outline(thumbs_up_joints(400, 200))
    assert a and b
    dx = np.mean([p[0] for p in b]) - np.mean([p[0] for p in a])
    dy = np.mean([p[1] for p in b]) - np.mean([p[1] for p in a])
    assert abs(dx - 100) < 6 and abs(dy + 100) < 6


@pytest.mark.parametrize("joints", [np.zeros((21, 2)), np.full((21, 2), np.nan), np.zeros((5, 2))])
def test_outline_of_nonsense_is_none(joints):
    assert hand_outline(joints) is None


def fake_hand_detector(hands, calls=None):
    def factory(path):
        calls is not None and calls.append(path)
        return lambda frame: hands

    return HandDetector(model_dir=None, downloader=lambda url, dest: None, finder_factory=factory)


def test_detector_returns_one_detection_per_hand_with_outline_and_box(tmp_path, monkeypatch):
    monkeypatch.setattr("app.hands.MODELS_DIR", tmp_path)
    det = fake_hand_detector([(0.97, thumbs_up_joints()), (0.2, thumbs_up_joints(500, 200))])
    found = det.detect(FRAME, ["thumbs up"])
    assert len(found) == 1, "the weak hand is dropped"
    d = found[0]
    assert d.label == "hand" and d.score == 0.97 and d.outline and len(d.outline) >= 4
    assert d.x <= min(p[0] for p in d.outline) and d.x + d.w >= max(p[0] for p in d.outline)


def test_detector_ignores_other_words_and_does_not_load(tmp_path, monkeypatch):
    monkeypatch.setattr("app.hands.MODELS_DIR", tmp_path)
    calls = []
    det = fake_hand_detector([(0.9, thumbs_up_joints())], calls)
    assert det.detect(FRAME, ["cup"]) == [] and calls == []
    assert "hand" in HAND_WORDS and "thumbs up" in HAND_WORDS


class Faces:
    def detect(self, frame, classes):
        return [Detection(10, 10, 50, 60, "face", 0.9)]


def test_routing_sends_hand_words_to_the_hand_detector(tmp_path, monkeypatch):
    monkeypatch.setattr("app.hands.MODELS_DIR", tmp_path)
    router = RoutingDetector(face_factory=Faces, hands_factory=lambda: fake_hand_detector([(0.9, thumbs_up_joints())]))
    found = router.detect(FRAME, ["face", "hand"])
    assert sorted(d.label for d in found) == ["face", "hand"] and router.warning is None


def test_routing_without_mediapipe_keeps_the_other_words_and_says_what_is_missing():
    def missing():
        raise ImportError("hand detection needs the mediapipe package: pip install mediapipe")

    router = RoutingDetector(face_factory=Faces, hands_factory=missing)
    found = router.detect(FRAME, ["face", "hand"])
    assert [d.label for d in found] == ["face"]
    assert router.warning and "mediapipe" in router.warning


def test_scan_returns_the_hands_own_outline(tmp_path, monkeypatch):
    from app.robocop import RobocopService

    monkeypatch.setattr("app.hands.MODELS_DIR", tmp_path)
    router = RoutingDetector(hands_factory=lambda: fake_hand_detector([(0.9, thumbs_up_joints())]))
    svc = RobocopService(scanner=router)
    svc._scan_frame = FRAME  # noqa: SLF001
    result = svc.scan("hand")
    assert [i["label"] for i in result["items"]] == ["hand"]
    assert result["items"][0]["outline"] and len(result["items"][0]["outline"]) >= 4


def test_nothing_is_downloaded_when_mediapipe_is_missing(tmp_path, monkeypatch):
    import importlib.util

    monkeypatch.setattr("app.hands.MODELS_DIR", tmp_path)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a, **k: None if name == "mediapipe" else object())
    fetched = []
    det = HandDetector(downloader=lambda url, dest: fetched.append(url))  # the real finder factory
    with pytest.raises(ImportError, match="mediapipe"):
        det.detect(FRAME, ["hand"])
    assert fetched == [], "the model is not downloaded when it could not be used"


def painted_hand(joints: np.ndarray, skin=(120, 160, 215)) -> np.ndarray:
    """A picture of a hand whose real edge is known: thin fingers (narrower than the generous joint silhouette)."""
    import cv2

    rng = np.random.default_rng(1)
    bg = cv2.GaussianBlur(cv2.resize(rng.integers(30, 70, (24, 32, 3), dtype=np.uint8), (640, 480)), (7, 7), 0)
    mask = np.zeros((480, 640), np.uint8)
    cv2.fillPoly(mask, [joints[[0, 1, 5, 9, 13, 17]].astype(np.int32)], 255)
    from app.hands import FINGERS

    for chain in FINGERS:
        cv2.polylines(mask, [joints[chain].astype(np.int32).reshape(-1, 1, 2)], False, 255, 14)
    bg[mask > 0] = skin
    return bg, mask


def open_hand_joints(cx=320, cy=300, s=100) -> np.ndarray:
    j = np.zeros((21, 2), np.float32)
    j[0] = (cx, cy + 0.6 * s)
    j[1], j[2], j[3], j[4] = (cx - 0.35 * s, cy + 0.3 * s), (cx - 0.6 * s, cy + 0.1 * s), (cx - 0.8 * s, cy - 0.1 * s), (cx - 1.0 * s, cy - 0.3 * s)
    for f, x in enumerate((-0.3, -0.1, 0.1, 0.3)):
        b = 5 + f * 4
        for k in range(4):
            j[b + k] = (cx + x * s * (1 + 0.1 * k), cy - 0.1 * s - 0.4 * s * k)
    return j


def test_refined_outline_follows_the_real_edge_closer_than_the_joints_alone():
    import cv2
    from app.hands import hand_outline, refine_outline

    joints = open_hand_joints()
    frame, truth = painted_hand(joints)

    def iou(poly):
        m = np.zeros_like(truth)
        cv2.fillPoly(m, [np.array(poly, np.int32)], 255)
        return float(np.logical_and(m > 0, truth > 0).sum() / np.logical_or(m > 0, truth > 0).sum())

    rough, refined = iou(hand_outline(joints)), iou(refine_outline(frame, joints))
    assert refined > rough + 0.1 and refined > 0.7, (rough, refined)


def test_refine_falls_back_to_the_joint_outline_on_a_flat_picture():
    from app.hands import hand_outline, refine_outline

    joints = thumbs_up_joints()
    assert refine_outline(FRAME, joints) is not None  # a black picture: nothing to separate, but never fails
    assert refine_outline(FRAME, np.zeros((21, 2))) is None
