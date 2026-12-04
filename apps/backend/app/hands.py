"""Hand detection for Terminator and the Robocop AI method: the word "hand" (also palm, thumb, thumbs up).

It uses Google's MediaPipe Hand Landmarker: a small model (about 8 MB, downloaded after the user agrees, like the
others) that finds a hand and its 21 joints (wrist, and four joints per finger). The `mediapipe` Python package runs
it; it is optional, because it is large: `pip install mediapipe` (or `python run.py --hands`).

The joints are turned into the hand's silhouette (`hand_outline`): the palm polygon plus every finger drawn as a thick
line, so a thumb held up shows as a thumb. That outline is what the wireframe mesh wraps.
"""
import atexit
import importlib.util
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .ai import MODELS_DIR, Detection
from .models import ModelSpec, models

HAND_FILE = "hand_landmarker.task"
HAND_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/" + HAND_FILE
HAND_SPEC = models.register(ModelSpec(
    "hands", "Hand detector (MediaPipe Hand Landmarker)", "finds hands and their finger joints", HAND_FILE, HAND_URL,
    "https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker", 8,
    min_bytes=1_000_000,
))
HAND_WORDS = {"hand", "hands", "palm", "thumb", "thumbs", "thumbs up", "thumbs-up"}
HAND_LABEL = "hand"
MIN_HAND_SCORE = 0.5
MAX_HANDS = 2

PALM = [0, 1, 5, 9, 13, 17]  # wrist, thumb base, and the base knuckle of each finger
FINGERS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]]  # thumb first

Finder = Callable[[np.ndarray], "list[tuple[float, np.ndarray]]"]  # BGR frame -> [(score, 21x2 joints in pixels)]


def _hand_masks(joints: np.ndarray, frame_shape: tuple[int, ...] | None = None):
    """Masks of a hand drawn from its joints on a canvas that covers the hand with a margin (cut to the frame when
    `frame_shape` is given). Returns (origin x, y, rough, sure, palm_len): `rough` is the generous silhouette (palm polygon
    plus every finger as a thick line, grown a little), `sure` a thin core that is certainly hand. None for nonsense."""
    joints = np.asarray(joints, np.float32).reshape(-1, 2)
    if joints.shape[0] != 21 or not np.isfinite(joints).all():
        return None
    palm_len = float(np.linalg.norm(joints[9] - joints[0]))
    if palm_len < 4:
        return None
    margin = palm_len * 0.8 + 2
    lo, hi = joints.min(axis=0) - margin, joints.max(axis=0) + margin
    if frame_shape is not None:
        lo, hi = np.maximum(lo, 0), np.minimum(hi, [frame_shape[1], frame_shape[0]])
    origin = np.floor(lo).astype(int)
    size = np.ceil(hi - origin).astype(int)
    if size.min() < 8 or size.max() > 4000:
        return None
    local = joints - origin
    shape = (int(size[1]), int(size[0]))

    def draw(finger_k: float, palm_shrink: float, grow: float) -> np.ndarray:
        mask = np.zeros(shape, np.uint8)
        cv2.fillPoly(mask, [local[PALM].astype(np.int32)], 255)
        if palm_shrink:
            k = max(3, int(palm_len * palm_shrink)) | 1
            mask = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        for i, chain in enumerate(FINGERS):
            thick = max(1, int(palm_len * finger_k * (1.2 if i == 0 else 1.0)))
            pts = local[chain].astype(np.int32)
            cv2.polylines(mask, [pts.reshape(-1, 1, 2)], False, 255, thick, cv2.LINE_AA)
            cv2.circle(mask, tuple(int(v) for v in pts[-1]), max(1, thick // 2), 255, -1)  # rounded finger tip
        if grow:
            k = max(3, int(palm_len * grow)) | 1
            mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        return mask

    # rough: the palm is wider than its joints, so it is grown; sure: thin lines and a shrunk palm
    return int(origin[0]), int(origin[1]), draw(0.3, 0.0, 0.18), draw(0.1, 0.14, 0.0), palm_len


def _polygon(mask: np.ndarray, origin: tuple[int, int], max_points: int = 60) -> list[tuple[int, int]] | None:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    biggest = max(contours, key=cv2.contourArea)
    eps = 0.008 * cv2.arcLength(biggest, True)
    poly = cv2.approxPolyDP(biggest, eps, True)
    while len(poly) > max_points:
        eps *= 1.3
        poly = cv2.approxPolyDP(biggest, eps, True)
    pts = poly.reshape(-1, 2) + np.array(origin)
    return [(int(x), int(y)) for x, y in pts] if len(pts) >= 3 else None


def hand_outline(joints: np.ndarray, max_points: int = 60) -> list[tuple[int, int]] | None:
    """The silhouette of a hand from its 21 joints (pixels) alone: palm polygon plus every finger as a thick line.
    Only as exact as the joints are; `refine_outline` makes it follow the real skin edge."""
    masks = _hand_masks(joints)
    if masks is None:
        return None
    ox, oy, rough, _, _ = masks
    return _polygon(rough, (ox, oy), max_points)


REFINE_SIDE = 200  # the hand region is shrunk to this many pixels (long side) for GrabCut
REFINE_ITERATIONS = 3
REFINE_AREA = (0.3, 1.6)  # the refined outline must have about the area of the rough one, else it is not trusted


def refine_outline(frame: np.ndarray, joints: np.ndarray, max_points: int = 60) -> list[tuple[int, int]] | None:
    """The hand's outline following its real edge: GrabCut run on the picture, started from the joint silhouette.
    Pixels along the fingers and in the palm are certainly hand, the generous silhouette is probably hand, a band around
    it probably background and everything farther out is background, so the forearm and the neighbours are not taken
    in. Returns the joint-only outline when anything looks wrong."""
    masks = _hand_masks(joints, frame.shape)
    if masks is None:
        return None
    ox, oy, rough, sure, palm_len = masks
    fallback = _polygon(rough, (ox, oy), max_points)
    h, w = rough.shape
    roi = frame[oy : oy + h, ox : ox + w]
    if roi.shape[:2] != rough.shape or min(h, w) < 16:
        return fallback
    band = cv2.dilate(rough, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, ((max(3, int(palm_len * 0.3)) | 1,) * 2)))
    init = np.full((h, w), cv2.GC_BGD, np.uint8)
    init[band > 0] = cv2.GC_PR_BGD
    init[rough > 0] = cv2.GC_PR_FGD
    init[sure > 0] = cv2.GC_FGD
    scale = min(1.0, REFINE_SIDE / max(h, w))
    if scale < 1.0:
        size = (max(8, int(w * scale)), max(8, int(h * scale)))
        roi = cv2.resize(roi, size, interpolation=cv2.INTER_AREA)
        init = cv2.resize(init, size, interpolation=cv2.INTER_NEAREST)
    try:
        cv2.grabCut(roi, init, None, np.zeros((1, 65)), np.zeros((1, 65)), REFINE_ITERATIONS, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return fallback
    fg = ((init == cv2.GC_FGD) | (init == cv2.GC_PR_FGD)).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg = cv2.morphologyEx(cv2.morphologyEx(fg, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    if scale < 1.0:
        fg = cv2.resize(fg, (w, h), interpolation=cv2.INTER_LINEAR)
        fg = (fg > 127).astype(np.uint8) * 255
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return fallback
    area = max(cv2.contourArea(c) for c in contours)
    reference = max(1.0, float(cv2.countNonZero(rough)))
    if not REFINE_AREA[0] <= area / reference <= REFINE_AREA[1]:
        return fallback
    return _polygon(fg, (ox, oy), max_points) or fallback


MISSING = "hand detection needs the mediapipe package: pip install mediapipe (or python run.py --hands), then restart the backend"


def require_mediapipe() -> None:
    """Raises ImportError (with what to do) when the optional package is not installed. Checked before the model is
    downloaded, so nothing is fetched that cannot be used."""
    if importlib.util.find_spec("mediapipe") is None:
        raise ImportError(MISSING)


def mediapipe_finder(model_path: Path) -> Finder:
    """A function that finds hands with the MediaPipe Hand Landmarker (needs `pip install mediapipe`)."""
    try:
        import mediapipe as mp  # noqa: PLC0415 (optional, heavy)
        from mediapipe.tasks.python import BaseOptions, vision  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(f"{MISSING} ({exc})") from exc
    landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        num_hands=MAX_HANDS,
        running_mode=vision.RunningMode.IMAGE,
    ))

    def close() -> None:
        try:
            landmarker.close()
        except Exception:  # the library's worker is already gone while Python shuts down
            pass

    atexit.register(close)

    def find(frame: np.ndarray) -> list[tuple[float, np.ndarray]]:
        h, w = frame.shape[:2]
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        result = landmarker.detect(image)
        hands = []
        for points, side in zip(result.hand_landmarks, result.handedness):
            joints = np.array([[p.x * w, p.y * h] for p in points], np.float32)
            hands.append((float(side[0].score), joints))
        return hands

    return find


class HandDetector:
    """`detect(frame, ["hand"])` returns one Detection per hand, with the hand's outline."""

    def __init__(
        self,
        model_dir: Path | None = None,
        downloader: Callable[[str, Path], None] = models.downloader("hands"),
        finder_factory: Callable[[Path], Finder] = mediapipe_finder,
    ):
        self._dir, self._downloader, self._finder_factory = model_dir, downloader, finder_factory
        self._find: Finder | None = None

    def _load(self) -> None:
        path = (self._dir or MODELS_DIR) / HAND_FILE
        if self._finder_factory is mediapipe_finder:
            require_mediapipe()
        if not path.exists():
            self._downloader(HAND_URL, path)
        self._find = self._finder_factory(path)

    def detect(self, frame: np.ndarray, classes: list[str]) -> list[Detection]:
        if not any(c in HAND_WORDS for c in classes):
            return []
        if self._find is None:
            self._load()
        found = []
        for score, joints in self._find(frame):  # type: ignore[misc]
            if score < MIN_HAND_SCORE:
                continue
            outline = refine_outline(frame, joints)
            if outline is None:
                continue
            xs, ys = [p[0] for p in outline], [p[1] for p in outline]
            found.append(Detection(
                float(min(xs)), float(min(ys)), float(max(xs) - min(xs)), float(max(ys) - min(ys)),
                HAND_LABEL, score, tuple(outline),
            ))
        return found
