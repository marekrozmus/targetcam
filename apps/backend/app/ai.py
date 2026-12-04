"""Shared pieces of the "ai" method: the detection record, the detector interface, word parsing and the models folder.

The detectors themselves are `faces.py` (YuNet) and `objects.py` (YOLOX), routed by `detectors.py`. Models are downloaded
once into the models folder (`TARGETCAM_MODELS`, default ~/.targetcam/models). TARGETCAM_AI_CONF sets the default
score cut-off.
"""
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

# Models live in one fixed per-user folder, outside the project (a project sync must not delete them).
MODELS_DIR = Path(os.environ.get("TARGETCAM_MODELS", Path.home() / ".targetcam" / "models"))
# The detectors report everything above a low floor; the tracker applies the real cut-off
# (`min_score`, adjustable live) so the UI can show what the model scored even when it is below it.
DEFAULT_MIN_SCORE = float(os.environ.get("TARGETCAM_AI_CONF", "0.35"))
MAX_CLASSES = 8


@dataclass(frozen=True)
class Detection:
    x: float
    y: float
    w: float
    h: float
    label: str
    score: float
    outline: tuple[tuple[int, int], ...] | None = None  # the object's own boundary, when the detector knows it (hands)


class Detector(Protocol):
    def detect(self, frame: np.ndarray, classes: list[str]) -> list[Detection]: ...


def parse_prompt(text: str) -> list[str]:
    """'pen, Scissors ,' -> ['pen', 'scissors']  (comma separated, lower case, de-duplicated)."""
    seen: list[str] = []
    for part in text.split(","):
        word = part.strip().lower()
        if word and word not in seen:
            seen.append(word)
    return seen[:MAX_CLASSES]


def describe_models(folder: Path | None = None) -> str:
    """One line listing what the models folder holds (so a re-download is visible in the backend window)."""
    folder = folder or MODELS_DIR
    files = sorted(p for p in folder.rglob("*") if p.is_file()) if folder.is_dir() else []
    if not files:
        return f"[targetcam] AI models folder {folder}: empty, models are downloaded on first use"
    listing = ", ".join(f"{p.relative_to(folder).as_posix()} ({p.stat().st_size / 1e6:.0f} MB)" for p in files)
    return f"[targetcam] AI models folder {folder}: {listing}"
