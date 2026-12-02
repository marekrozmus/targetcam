"""Finds a small fixed list of everyday things (cup, phone, person...) with YOLOX, no PyTorch.

YOLOX-S from the OpenCV Zoo (Apache-2.0, 35 MB ONNX) knows the 80 COCO object classes; Targetcam offers a handful of
them (`OBJECT_WORDS`). The file is downloaded once into the models folder (`TARGETCAM_MODELS`, default
~/.targetcam/models) the first time such a word is looked for, and runs through OpenCV's DNN module on the CPU.

A pen is NOT in the list: it is too thin for a general detector. Use the "auto" method for that.
"""
import os
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .ai import MODELS_DIR, Detection
from .models import ModelSpec, models

YOLOX_FILE = "object_detection_yolox_2022nov.onnx"
YOLOX_URL = os.environ.get(
    "TARGETCAM_OBJECTS_URL",
    "https://github.com/opencv/opencv_zoo/raw/main/models/object_detection_yolox/" + YOLOX_FILE,
)
MIN_MODEL_BYTES = 5_000_000  # the real file is about 35 MB; anything much smaller is an error page
OBJECTS_SPEC = models.register(ModelSpec(
    "objects", "Object detector (YOLOX-S)", "finds everyday things: person, cup, phone...", YOLOX_FILE, YOLOX_URL,
    "https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_yolox", 35,
    min_bytes=MIN_MODEL_BYTES,
))
INPUT_SIZE = 640
STRIDES = (8, 16, 32)
NMS_IOU = 0.45
FLOOR_SCORE = 0.05  # everything above is reported, the tracker applies the real cut-off

# the words offered -> the COCO class id (0-based, in the order of the 80 COCO classes)
OBJECT_CLASSES: dict[str, int] = {
    "person": 0,
    "backpack": 24,
    "bottle": 39,
    "cup": 41,
    "banana": 46,
    "apple": 47,
    "chair": 56,
    "tv": 62,
    "laptop": 63,
    "mouse": 64,
    "remote": 65,
    "keyboard": 66,
    "phone": 67,
    "book": 73,
    "clock": 74,
    "scissors": 76,
}
SYNONYMS = {
    "people": "person", "human": "person", "man": "person", "woman": "person",
    "mug": "cup", "glass": "cup", "cups": "cup", "bottles": "bottle",
    "monitor": "tv", "screen": "tv", "television": "tv",
    "cellphone": "phone", "smartphone": "phone", "mobile": "phone", "phones": "phone",
    "computer": "laptop", "notebook": "laptop",
    "controller": "remote", "books": "book",
}
OBJECT_WORDS = sorted(OBJECT_CLASSES)


def object_word(word: str) -> str | None:
    """The offered word a typed word means (`mug` -> `cup`), or None if it is not in the list."""
    word = SYNONYMS.get(word, word)
    return word if word in OBJECT_CLASSES else None


def preprocess(frame: np.ndarray) -> tuple[np.ndarray, float]:
    """Letterbox to 640x640 (grey padding, picture in the top-left corner); returns the NCHW blob and the scale."""
    h, w = frame.shape[:2]
    ratio = min(INPUT_SIZE / h, INPUT_SIZE / w)
    resized = cv2.resize(frame, (max(1, int(w * ratio)), max(1, int(h * ratio))), interpolation=cv2.INTER_LINEAR)
    padded = np.full((INPUT_SIZE, INPUT_SIZE, 3), 114, np.uint8)
    padded[: resized.shape[0], : resized.shape[1]] = resized
    return padded.transpose(2, 0, 1)[None].astype(np.float32), ratio  # raw 0..255 BGR, no normalisation


def _grids() -> tuple[np.ndarray, np.ndarray]:
    grids, strides = [], []
    for s in STRIDES:
        n = INPUT_SIZE // s
        xv, yv = np.meshgrid(np.arange(n), np.arange(n))
        grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
        strides.append(np.full((n * n, 1), s))
    return np.concatenate(grids).astype(np.float32), np.concatenate(strides).astype(np.float32)


_GRIDS = _grids()


def decode(output: np.ndarray, ratio: float, class_ids: dict[int, str], floor: float = FLOOR_SCORE) -> list[Detection]:
    """YOLOX output (8400 rows of cx, cy, w, h, objectness, 80 class scores; the offsets are relative to the grid
    cell and stride) -> detections of the wanted classes in the picture's own pixels. `class_ids`: class id -> label."""
    rows = np.array(output, np.float32).reshape(-1, output.shape[-1])
    grid, stride = _GRIDS
    centres = (rows[:, :2] + grid) * stride
    sizes = np.exp(rows[:, 2:4]) * stride
    scores = rows[:, 4:5] * rows[:, 5:]  # objectness x class score
    found: list[Detection] = []
    for cid, label in class_ids.items():
        s = scores[:, cid]
        keep = np.flatnonzero(s >= floor)
        if keep.size == 0:
            continue
        boxes = np.concatenate([centres[keep] - sizes[keep] / 2, sizes[keep]], axis=1) / ratio  # x, y, w, h
        for i in np.array(cv2.dnn.NMSBoxes(boxes.tolist(), s[keep].tolist(), floor, NMS_IOU)).reshape(-1):
            x, y, w, h = (float(v) for v in boxes[int(i)])
            found.append(Detection(x, y, w, h, label, float(s[keep][int(i)])))
    return found


class ObjectDetector:
    """Finds the offered everyday things by their words. `detect(frame, ["cup", "mug"])` returns Detections whose
    label is the word asked for."""

    def __init__(
        self,
        model_dir: Path | None = None,
        downloader: Callable[[str, Path], None] = models.downloader("objects"),
        net_factory: Callable[[str], "cv2.dnn.Net"] = cv2.dnn.readNetFromONNX,
    ):
        self._dir, self._downloader, self._net_factory = model_dir, downloader, net_factory
        self._net = None

    def _load(self) -> None:
        path = (self._dir or MODELS_DIR) / YOLOX_FILE
        if not path.exists():
            self._downloader(YOLOX_URL, path)
        self._net = self._net_factory(str(path))

    def detect(self, frame: np.ndarray, classes: list[str]) -> list[Detection]:
        wanted = {OBJECT_CLASSES[w]: c for c in classes if (w := object_word(c)) is not None}
        if not wanted:
            return []
        if self._net is None:
            self._load()
        blob, ratio = preprocess(frame)
        self._net.setInput(blob)  # type: ignore[union-attr]
        output = self._net.forward()  # type: ignore[union-attr]
        return decode(output, ratio, wanted)
