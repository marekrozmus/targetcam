"""Facial expression reading with the FER+ model (Microsoft, 35 MB ONNX) through OpenCV: no PyTorch.

It looks at a 64x64 grayscale crop of a face and returns a probability for 8 expressions. This is a toy:
expressions on a webcam are read with modest accuracy (a smile is easy, "sad" and "angry" are often a neutral face),
and an expression is not what a person feels.

The model file is downloaded once into the models folder (`TARGETCAM_MODELS`, default ~/.targetcam/models).
"""
import os
import threading
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .ai import MODELS_DIR
from .models import ModelSpec, models

RETRY_SECONDS = 2.0  # wait this long before trying to load the model again after a failure
EMOTION_FILE = "emotion-ferplus-8.onnx"
EMOTION_URL = os.environ.get(
    "TARGETCAM_EMOTION_URL",
    "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/" + EMOTION_FILE,
)
EMOTION_MIN_BYTES = 10_000_000  # the real file is about 35 MB; a Git LFS pointer or an error page is tiny
FACE_MARGIN = 0.1  # the face box is grown by this share on every side before cropping
SMOOTHING = 0.35  # weight of the newest frame in the running average (lower = steadier, slower)
DEFAULT_SENSITIVITY = 2.5  # how easily a non-neutral expression wins over neutral (1 = model as it is, up to 8)
SENSITIVITY_RANGE = (1.0, 8.0)
CALIBRATION_FRAMES = 45  # about 1.5 s of the resting face
BASELINE_EPS = 0.02  # keeps a tiny resting probability from turning noise into a huge ratio
FULL_SCALE_RATIO = 5.0  # an expression this many times stronger than at rest fills its bar

# Output order of FER+, and the words shown to the user.
FERPLUS_LABELS = ["neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear", "contempt"]
FRIENDLY = {
    "neutral": "neutral", "happiness": "happy", "surprise": "surprised", "sadness": "sad",
    "anger": "angry", "disgust": "disgusted", "fear": "scared", "contempt": "smirking",
}
LABELS = [FRIENDLY[name] for name in FERPLUS_LABELS]


EMOTION_SPEC = models.register(ModelSpec(
    "emotion", "Expression model (FER+)", "reads the expression of a face", EMOTION_FILE, EMOTION_URL,
    "https://github.com/onnx/models/tree/main/validated/vision/body_analysis/emotion_ferplus", 35,
    min_bytes=EMOTION_MIN_BYTES,
))
_download = models.downloader("emotion")


class EmotionClassifier:
    """Loads in a background thread (the first run downloads the model), then `classify()` takes about 5 ms."""

    def __init__(
        self,
        model_dir: Path | None = None,
        downloader: Callable[[str, Path], None] = _download,
        net_factory: Callable[[str], "cv2.dnn.Net"] = cv2.dnn.readNetFromONNX,
    ):
        self._dir, self._downloader, self._net_factory = model_dir, downloader, net_factory
        self._net = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.error: str | None = None
        self._retry_at = 0.0  # a failed load (or a download not agreed yet) is retried after this time

    @property
    def ready(self) -> bool:
        return self._net is not None

    @property
    def loading(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start_loading(self) -> None:
        """Idempotent. A failed load is retried the next time this is called."""
        with self._lock:
            if self._net is not None or self.loading or time.monotonic() < self._retry_at:
                return
            self.error = None
            self._thread = threading.Thread(target=self._load, name="emotion-model", daemon=True)
            self._thread.start()

    def _load(self) -> None:
        try:
            path = (self._dir or MODELS_DIR) / EMOTION_FILE
            if not path.exists():
                self._downloader(EMOTION_URL, path)
            self._net = self._net_factory(str(path))
        except Exception as exc:
            self.error = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
            self._retry_at = time.monotonic() + RETRY_SECONDS

    def classify(self, frame: np.ndarray, box) -> dict[str, float] | None:
        """Probabilities per friendly label for the face in `box` (anything with x, y, w, h), or None."""
        if self._net is None:
            return None
        h, w = frame.shape[:2]
        mx, my = FACE_MARGIN * box.w, FACE_MARGIN * box.h
        x0, y0 = max(0, int(box.x - mx)), max(0, int(box.y - my))
        x1, y1 = min(w, int(box.x + box.w + mx)), min(h, int(box.y + box.h + my))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None
        gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        # raw 0..255 values: dividing by 255 makes the model answer the same for every face (checked)
        crop = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
        self._net.setInput(crop.reshape(1, 1, 64, 64))
        logits = np.asarray(self._net.forward(), np.float64).reshape(-1)
        e = np.exp(logits - logits.max())
        probs = e / e.sum()
        return {label: float(p) for label, p in zip(LABELS, probs)}


class EmotionSmoother:
    """Running average of the probabilities, so the label does not flicker from frame to frame."""

    def __init__(self, weight: float = SMOOTHING):
        self.weight = weight
        self._avg: dict[str, float] | None = None

    def reset(self) -> None:
        self._avg = None

    def update(self, scores: dict[str, float]) -> dict:
        if self._avg is None:
            self._avg = dict(scores)
        else:
            self._avg = {k: (1 - self.weight) * self._avg[k] + self.weight * scores[k] for k in scores}
        label = max(self._avg, key=self._avg.get)  # type: ignore[arg-type]
        return {
            "label": label,
            "score": round(self._avg[label], 3),
            "scores": {k: round(v, 3) for k, v in self._avg.items()},
        }


class EmotionAdjuster:
    """Makes the model usable on a webcam, where FER+ says "neutral" for almost everything but a smile.

    Without a baseline the neutral score is divided by `sensitivity`, so other expressions win more easily.
    With a baseline (the user's resting face, see `calibrate`) every expression is compared with how strongly
    the model reports it on THAT face at rest: only a clear rise counts, whatever the model's bias, the lighting
    or the glasses. The scores then say how far from the resting face each expression is (0..1)."""

    def __init__(self, sensitivity: float = DEFAULT_SENSITIVITY):
        self.sensitivity = sensitivity
        self.baseline: dict[str, float] | None = None

    def set_sensitivity(self, value: float) -> None:
        lo, hi = SENSITIVITY_RANGE
        if not lo <= value <= hi:
            raise ValueError(f"sensitivity must be between {lo:g} and {hi:g}")
        self.sensitivity = value

    def apply(self, probs: dict[str, float]) -> dict:
        s = self.sensitivity
        if self.baseline is None:
            weighted = {k: v * (1 / s if k == "neutral" else 1.0) for k, v in probs.items()}
            total = sum(weighted.values()) or 1.0
            scores = {k: v / total for k, v in weighted.items()}
            label = max(scores, key=scores.get)  # type: ignore[arg-type]
        else:
            ratio = {k: (probs[k] + BASELINE_EPS) / (self.baseline[k] + BASELINE_EPS) for k in probs}
            dev = {k: min(1.0, max(0.0, (r - 1) / (FULL_SCALE_RATIO - 1))) for k, r in ratio.items() if k != "neutral"}
            top = max(dev, key=lambda k: ratio[k])
            strongest = max(dev.values())
            scores = {**dev, "neutral": 1.0 - strongest}
            # a non-neutral label needs a clear rise over the resting face: 1 + 2/s times (s = 2.5: x1.8)
            label = top if ratio[top] >= 1 + 2 / s else "neutral"
        return {
            "label": label,
            "score": round(scores[label], 3),
            "scores": {k: round(v, 3) for k, v in scores.items()},
            "raw": {k: round(v, 3) for k, v in probs.items()},  # what the model itself said (smoothed)
            "calibrated": self.baseline is not None,
        }


class Calibration:
    """Collects the resting face: the average of the model's output over a number of frames."""

    def __init__(self, frames: int = CALIBRATION_FRAMES):
        self.frames, self._sum, self._n = frames, {}, 0

    @property
    def done(self) -> bool:
        return self._n >= self.frames

    def add(self, probs: dict[str, float]) -> None:
        for k, v in probs.items():
            self._sum[k] = self._sum.get(k, 0.0) + v
        self._n += 1

    def baseline(self) -> dict[str, float]:
        return {k: v / max(self._n, 1) for k, v in self._sum.items()}
