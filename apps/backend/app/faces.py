"""Face, eye and head detection with OpenCV's YuNet (no PyTorch, about 10 ms per frame).

The model is a 230 KB ONNX file (OpenCV Zoo). It is downloaded once into the models folder
(`TARGETCAM_MODELS`, default ~/.targetcam/models) on first use.

Faces that fill most of the picture (a webcam close-up) are missed at full size, so the picture is
also searched at smaller sizes and the results are merged.
"""
import os
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .ai import MODELS_DIR, Detection
from .models import MIN_MODEL_BYTES, ModelSpec, download_file, models  # noqa: F401 (re-exported for the tests)

YUNET_FILE = "face_detection_yunet_2023mar.onnx"
YUNET_URL = os.environ.get(
    "TARGETCAM_YUNET_URL",
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/" + YUNET_FILE,
)
YUNET_SPEC = models.register(ModelSpec(
    "yunet", "Face detector (YuNet)", "finds faces, eyes and heads", YUNET_FILE, YUNET_URL,
    "https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet", 0.23,
))
SCORE_THRESHOLD = 0.5
SCALES = (1.0, 0.5, 0.3)  # full size finds small faces, smaller copies find faces that fill the frame
FACE_WORDS = {"face": "face", "faces": "face", "eye": "eye", "eyes": "eye", "head": "head", "heads": "head"}


def plausible(r: np.ndarray) -> bool:
    """Does this YuNet row look like a real face? False 'faces' on clothes or a torso often fail: the eyes must
    be level and in the upper part of the box, a sensible distance apart, with nose and mouth below them."""
    x, y, w, h = (float(v) for v in r[:4])
    if w <= 0 or h <= 0 or not 0.8 <= h / w <= 1.9:
        return False
    (rx, ry), (lx, ly), (_, ny), (_, mry), (_, mly) = r[4:14].reshape(5, 2).astype(float)
    eye_dist = abs(lx - rx)
    eyes_y = (ry + ly) / 2
    return (
        0.25 * w <= eye_dist <= 0.8 * w
        and y <= eyes_y <= y + 0.6 * h
        and abs(ry - ly) <= 0.5 * eye_dist  # level, allowing a tilted head
        and eyes_y < ny < (mry + mly) / 2  # eyes above nose above mouth
    )


def rows_to_detections(rows: np.ndarray, wanted: set[str], frame_w: int, frame_h: int) -> list[Detection]:
    """YuNet rows (x, y, w, h, 5 landmark pairs, score) -> face / eye / head detections."""
    found: list[Detection] = []
    for r in rows:
        x, y, w, h = (float(v) for v in r[:4])
        score = float(r[14])
        if "face" in wanted:
            found.append(Detection(x, y, w, h, "face", score))
        if "head" in wanted:  # the face box grown to include forehead, hair and ears
            hx, hy = x - 0.2 * w, y - 0.45 * h
            hw, hh = 1.4 * w, 1.55 * h
            hx2, hy2 = min(hx + hw, frame_w), min(hy + hh, frame_h)
            hx, hy = max(hx, 0.0), max(hy, 0.0)
            found.append(Detection(hx, hy, hx2 - hx, hy2 - hy, "head", score))
        if "eye" in wanted:
            side = max(6.0, 0.22 * w)
            for ex, ey in r[4:8].reshape(2, 2):  # the two eye landmarks
                found.append(Detection(float(ex) - side / 2, float(ey) - side / 2, side, side, "eye", score))
    return found


def merge_faces(rows: list[np.ndarray]) -> np.ndarray:
    """Same face found at several scales: keep the best-scoring row of each overlapping group."""
    if not rows:
        return np.zeros((0, 15), np.float32)
    boxes = [[float(r[0]), float(r[1]), float(r[2]), float(r[3])] for r in rows]
    scores = [float(r[14]) for r in rows]
    keep = cv2.dnn.NMSBoxes(boxes, scores, 0.0, 0.4)
    return np.array([rows[int(i)] for i in np.array(keep).reshape(-1)], np.float32)


class FaceDetector:
    """Finds "face", "eye" and "head" (a Detection per eye)."""

    def __init__(self, model_dir: Path | None = None, downloader: Callable[[str, Path], None] = models.downloader("yunet")):
        self._dir = model_dir
        self._downloader = downloader
        self._nets: dict[float, "cv2.FaceDetectorYN"] = {}
        self._path: Path | None = None

    def _model_path(self) -> Path:
        if self._path is None:
            path = (self._dir or MODELS_DIR) / YUNET_FILE
            if not path.exists():
                self._downloader(YUNET_URL, path)
            self._path = path
        return self._path

    def _net(self, scale: float, w: int, h: int) -> "cv2.FaceDetectorYN":
        net = self._nets.get(scale)
        if net is None:
            net = cv2.FaceDetectorYN.create(str(self._model_path()), "", (w, h), SCORE_THRESHOLD, 0.3, 50)
            self._nets[scale] = net
        net.setInputSize((w, h))
        return net

    def detect(self, frame: np.ndarray, wanted: set[str]) -> list[Detection]:
        """`wanted` is a subset of {"face", "eye", "head"}."""
        height, width = frame.shape[:2]
        rows: list[np.ndarray] = []
        for scale in SCALES:
            img = frame if scale == 1.0 else cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            h, w = img.shape[:2]
            if min(h, w) < 32:
                continue
            _, faces = self._net(scale, w, h).detect(img)
            for f in ([] if faces is None else faces):
                f = np.array(f, np.float32)
                f[:14] /= scale  # back to full-size coordinates
                if plausible(f):
                    rows.append(f)
        return rows_to_detections(merge_faces(rows), wanted, width, height)
