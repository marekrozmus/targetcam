"""The detector behind the Robocop "ai" method: picks the right model for each word.

  face, eye(s), head            -> YuNet (OpenCV): fast, accurate
  hand, thumb(s up)             -> MediaPipe Hand Landmarker (hands.py, needs the optional mediapipe package)
  person, cup, phone, ...       -> YOLOX (OpenCV DNN): a small fixed list of everyday things (see objects.py)
  anything else (pen, pencil)   -> not detectable here; the note says so (a pen: use the "auto" method)
"""
from typing import Callable

import numpy as np

from .ai import Detection, Detector
from .faces import FACE_WORDS, FaceDetector
from .hands import HAND_WORDS, HandDetector
from .objects import OBJECT_WORDS, ObjectDetector, object_word

PEN_WORDS = {"pen", "pens", "pencil", "pencils", "marker", "markers"}


class RoutingDetector:
    def __init__(
        self,
        face_factory: Callable[[], Detector] = FaceDetector,  # type: ignore[assignment]
        objects_factory: Callable[[], Detector] = ObjectDetector,
        hands_factory: Callable[[], Detector] = HandDetector,
    ):
        self._face_factory, self._objects_factory, self._hands_factory = face_factory, objects_factory, hands_factory
        self._face = None
        self._hands = None
        self._objects = None
        self.warning: str | None = None  # something the caller should tell the user

    def detect(self, frame: np.ndarray, classes: list[str]) -> list[Detection]:
        face_words = sorted({FACE_WORDS[c] for c in classes if c in FACE_WORDS})
        hand_words = [c for c in classes if c in HAND_WORDS]
        objects = [c for c in classes if c not in FACE_WORDS and c not in HAND_WORDS and object_word(c) is not None]
        unknown = [c for c in classes if c not in FACE_WORDS and c not in HAND_WORDS and object_word(c) is None]
        found: list[Detection] = []
        self.warning = None
        if face_words:
            if self._face is None:
                self._face = self._face_factory()
            found += self._face.detect(frame, set(face_words))  # type: ignore[arg-type]
        if objects:
            if self._objects is None:
                self._objects = self._objects_factory()
            found += self._objects.detect(frame, objects)
        if hand_words:
            try:
                if self._hands is None:
                    self._hands = self._hands_factory()
                found += self._hands.detect(frame, hand_words)
            except ImportError as exc:  # mediapipe is optional: the other words keep working
                self.warning = str(exc)
        if unknown:
            if any(w in PEN_WORDS for w in unknown):
                self.warning = f"{', '.join(unknown)}: a pen is too thin for the detector. Use the Auto method (show it and hold it still)"
            else:
                self.warning = f"{', '.join(unknown)}: not in the list. Try: face, eye, head, hand, {', '.join(OBJECT_WORDS)}"
        return found
