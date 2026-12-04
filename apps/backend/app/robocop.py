"""Robocop mode: pick a normal (visible light) camera and track one locked target.

Flow: choose a camera -> the service streams it -> the user draws a box around the
pen -> a tracker follows only that box. Nothing else is detected or drawn.

Finding methods are pluggable (`METHODS`). Only "lock" (draw a box, an OpenCV tracker
follows it) exists now; colour tracking or an AI detector can be added later by
implementing the `Tracker` protocol and registering it.
"""
import json
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

import cv2
import numpy as np

from .ai import DEFAULT_MIN_SCORE, Detector, parse_prompt
from .detectors import RoutingDetector
from .emotion import Calibration, EmotionAdjuster, EmotionClassifier, EmotionSmoother
from .faces import FACE_WORDS
from .models import ModelNeeded
from .objects import OBJECT_WORDS
from .segment import segment_outline

MAX_INDEX = 6  # Windows camera indices are contiguous, a few are plenty
PROBE_TIMEOUT = 5.0  # seconds; a camera that hangs on open/read is reported as not working
MISS_LIMIT = 2  # stop scanning after this many consecutive indices that do not open
RECONNECT_DELAY = 2.0
JPEG_QUALITY = 80
REQUEST_SIZE = (640, 480)  # ask for VGA: plenty for tracking, light to stream
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
# DirectShow on Windows: measured on the dev machine (2026-11-22), MSMF took 4 s to open one webcam
# and hung on another, while DSHOW opened all of them in under a second. (The thermal camera still
# uses MSMF in camera.py, it needs the raw frames.)
BACKEND = {"win32": cv2.CAP_DSHOW, "darwin": cv2.CAP_AVFOUNDATION}.get(sys.platform, cv2.CAP_ANY)


# ---------------------------------------------------------------- cameras

class VisibleCamera:
    """A normal webcam returning BGR frames (same open/read/close shape as P2Camera)."""

    def __init__(self, index: int, request_size: bool = True):
        self.index = index
        self.request_size = request_size  # the scan skips this: fewer things that can hang
        self._cap: cv2.VideoCapture | None = None

    def open(self) -> "VisibleCamera":
        cap = cv2.VideoCapture(self.index, BACKEND)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"cannot open camera index {self.index}")
        if self.request_size:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, REQUEST_SIZE[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, REQUEST_SIZE[1])
        self._cap = cap
        return self

    def read(self) -> np.ndarray:
        if self._cap is None:
            raise RuntimeError("camera is not open")
        for _ in range(10):  # first frames can be empty
            ok, frame = self._cap.read()
            if ok and frame is not None and frame.ndim == 3:
                return frame
        raise RuntimeError("camera returned no frame")

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "VisibleCamera":
        return self.open()

    def __exit__(self, *exc) -> None:
        self.close()


def looks_like_p2(width: int, height: int) -> bool:
    """The thermal camera shows up as 256 wide (192 or 384 high); never offer it here."""
    return width == 256 and height in (192, 384)


def _probe_blocking(index: int) -> dict | None:
    try:
        with VisibleCamera(index, request_size=False) as cam:
            h, w = cam.read().shape[:2]
    except Exception:
        return None
    return {"index": index, "width": int(w), "height": int(h)}


def probe(index: int, timeout: float = PROBE_TIMEOUT) -> dict | None:
    """Open a camera briefly and report its frame size, or None if it does not work.

    Runs in a separate process (`python -m app.probe_cli N`): a camera driver that hangs
    is killed on timeout, and one that crashes natively only takes that process down,
    never the backend."""
    try:
        done = subprocess.run(
            [sys.executable, "-m", "app.probe_cli", str(index)],
            cwd=str(Path(__file__).resolve().parents[1]),
            capture_output=True,
            text=True,
            timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if done.returncode != 0:
            return None
        return json.loads(done.stdout.strip().splitlines()[-1])
    except Exception:  # timeout, crash, bad output
        return None


def list_cameras(
    exclude: set[int] = frozenset(),  # type: ignore[assignment]
    skip: set[int] = frozenset(),  # type: ignore[assignment]
    max_index: int = MAX_INDEX,
    prober: Callable[[int], dict | None] = probe,
    miss_limit: int = MISS_LIMIT,
) -> list[dict]:
    """Working cameras. `exclude`: never probe (e.g. the thermal one in use).
    `skip`: not probed either, but the caller adds them itself (already open here).
    Stops after `miss_limit` consecutive indices that do not work."""
    found = []
    misses = 0
    for i in range(max_index):
        if i in exclude or i in skip:
            misses = 0  # a known camera sits here, so the numbering continues
            continue
        info = prober(i)
        if info is None:
            misses += 1
            if misses >= miss_limit:
                break
            continue
        misses = 0
        if not looks_like_p2(info["width"], info["height"]):
            found.append(info)
    return found


# ---------------------------------------------------------------- trackers

@dataclass(frozen=True)
class Box:
    x: float
    y: float
    w: float
    h: float


class Tracker(Protocol):
    """A way of finding the target. `select` is called when the user draws a box."""

    name: str
    reacquires: bool  # keep searching after the target is lost (and pick it up again)
    needs_selection: bool  # True: the user draws a box; False: the method finds the target itself
    note: str | None  # why the last select() failed, shown to the user

    def reset(self) -> None: ...
    def select(self, frame: np.ndarray, box: Box) -> bool: ...
    def update(self, frame: np.ndarray) -> Box | None: ...  # None: target lost
    @property
    def detail(self) -> str | None: ...  # e.g. which OpenCV tracker is in use


def make_cv_tracker() -> tuple[object, str]:
    """Best OpenCV tracker available here. Vit (needs a model file) > CSRT > MIL."""
    vit_model = MODELS_DIR / "vittrack.onnx"
    if vit_model.exists() and hasattr(cv2, "TrackerVit_create"):
        try:
            params = cv2.TrackerVit_Params()
            params.net = str(vit_model)
            return cv2.TrackerVit_create(params), "vit"
        except Exception:
            pass  # fall through to the next one
    legacy = getattr(cv2, "legacy", None)
    for factory, name in (
        (getattr(cv2, "TrackerCSRT_create", None), "csrt"),
        (getattr(legacy, "TrackerCSRT_create", None), "csrt"),
        (getattr(cv2, "TrackerMIL_create", None), "mil"),
    ):
        if factory is not None:
            return factory(), name
    raise RuntimeError("this OpenCV build has no usable tracker")


class LockTracker:
    """User draws a box; an OpenCV tracker follows it."""

    name = "lock"
    reacquires = False  # once an OpenCV tracker loses the target it cannot find it again
    needs_selection = True
    note: str | None = None

    def __init__(self) -> None:
        self._tracker = None
        self._backend: str | None = None

    @property
    def detail(self) -> str | None:
        return self._backend

    def reset(self) -> None:
        self._tracker = None

    def select(self, frame: np.ndarray, box: Box) -> bool:
        tracker, backend = make_cv_tracker()
        try:
            tracker.init(frame, (int(box.x), int(box.y), int(box.w), int(box.h)))  # type: ignore[attr-defined]
        except cv2.error:
            return False
        self._tracker, self._backend = tracker, backend
        return True

    def update(self, frame: np.ndarray) -> Box | None:
        if self._tracker is None:
            return None
        ok, bbox = self._tracker.update(frame)  # type: ignore[attr-defined]
        if not ok:
            return None
        x, y, w, h = (float(v) for v in bbox)
        return Box(x, y, w, h)


# Colour tracking tuning (OpenCV HSV: hue 0..179, saturation and value 0..255)
SAT_MIN = 70  # pixels paler than this are treated as background/white when learning the colour
VAL_MIN = 60
HUE_BIN, SAT_BIN = 6, 32  # the learned colour is a set of (hue, saturation) cells of this size
HUE_BINS, SAT_BINS = 180 // HUE_BIN, 256 // SAT_BIN
RING_MARGIN = 0.75  # the "surroundings" are the box grown by this share of its larger side
EXCLUSIVE = 0.85  # a colour belongs to the target only if this share of it lies inside the box
MIN_MASS = 0.004  # ... and it covers at least this share of the box
KEEP_SHARE = 0.3  # cells at least this share as common inside as the best one are kept
MIN_BLOB_AREA = 25  # pixels; a thin pen still has hundreds
HOLD_FRAMES = 10  # keep the last box this many frames when the colour briefly disappears


def hue_distance(hue: np.ndarray, ref: int) -> np.ndarray:
    d = np.abs(hue.astype(np.int16) - ref)
    return np.minimum(d, 180 - d)


def _smooth_hue(h: np.ndarray) -> np.ndarray:
    """Blur a (hue, saturation) histogram along the circular hue axis, so a colour that sits on a
    cell border is not split into two weak halves."""
    return 0.25 * np.roll(h, 1, axis=0) + 0.5 * h + 0.25 * np.roll(h, -1, axis=0)


class ColorTracker:
    """Learns the colour of the target from the drawn box, then follows the best blob of that colour in
    the whole frame. Re-acquires the target when it comes back.

    Only colours that are (almost) exclusive to the box are learned: if the box holds a pen and a lot of
    face, skin is everywhere around it too and is ignored, while the pen's colour is only inside."""

    name = "color"
    reacquires = True
    needs_selection = True
    note: str | None = None

    def __init__(self) -> None:
        self._lut: np.ndarray | None = None  # (hue cell, saturation cell) -> belongs to the target
        self._vmin = 50
        self._hue_deg = 0
        self._last: Box | None = None
        self._missed = 0
        self.confirmed = False  # the last update() really saw the colour (did not just hold the old box)
        self.shape: list[tuple[int, int]] | None = None  # outline of the target, for the HUD fill

    @property
    def detail(self) -> str | None:
        return None if self._lut is None else f"hue {self._hue_deg}\u00b0"

    @property
    def current(self) -> Box | None:
        return self._last

    def reset(self) -> None:
        self._lut, self._last, self._missed, self.note = None, None, 0, None
        self.confirmed = False
        self.shape = None

    def select(self, frame: np.ndarray, box: Box, region: np.ndarray | None = None) -> bool:
        """`region` (optional, frame-sized mask) says which pixels are the target; default: the whole box."""
        h, w = frame.shape[:2]
        x0, y0 = max(0, int(box.x)), max(0, int(box.y))
        x1, y1 = min(w, int(box.x + box.w)), min(h, int(box.y + box.h))
        if x1 - x0 < 2 or y1 - y0 < 2:
            self.note = "empty box"
            return False
        m = int(RING_MARGIN * max(x1 - x0, y1 - y0))
        rx0, ry0, rx1, ry1 = max(0, x0 - m), max(0, y0 - m), min(w, x1 + m), min(h, y1 + m)
        hsv = cv2.cvtColor(frame[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2HSV)
        inside = np.zeros(hsv.shape[:2], bool)
        inside[y0 - ry0:y1 - ry0, x0 - rx0:x1 - rx0] = True
        if region is not None:
            inside = region[ry0:ry1, rx0:rx1] > 0
            if not inside.any():
                self.note = "empty box"
                return False
        colourful = (hsv[..., 1] >= SAT_MIN) & (hsv[..., 2] >= VAL_MIN)
        cell = (hsv[..., 0] // HUE_BIN).astype(np.int32) * SAT_BINS + (hsv[..., 1] // SAT_BIN).astype(np.int32)

        def hist(mask: np.ndarray) -> np.ndarray:
            counts = np.bincount(cell[mask & colourful], minlength=HUE_BINS * SAT_BINS)
            return counts.reshape(HUE_BINS, SAT_BINS).astype(np.float32)

        n_in, n_out = int(inside.sum()), int((~inside).sum())
        in_share = _smooth_hue(hist(inside) / n_in)  # share of the box area, per colour cell
        # little surroundings (box fills the frame): nothing to compare with, so nothing is "common"
        out_share = _smooth_hue(hist(~inside) / n_out) if n_out >= 0.25 * n_in else np.zeros_like(in_share)
        exclusive = in_share / np.maximum(in_share + out_share, 1e-9)  # 1 = only inside, 0.5 = equally everywhere
        candidates = (exclusive >= EXCLUSIVE) & (in_share >= MIN_MASS)
        if not candidates.any():
            self.note = "no colour in that box stands out from its surroundings"
            return False
        best_mass = float(in_share[candidates].max())
        lut = candidates & (in_share >= KEEP_SHARE * best_mass)
        hue_cell, sat_cell = np.unravel_index(int(np.argmax(np.where(lut, in_share, 0))), lut.shape)

        vals = hsv[..., 2][inside & colourful & lut[(hsv[..., 0] // HUE_BIN), (hsv[..., 1] // SAT_BIN)]]
        self._vmin = max(40, int(np.percentile(vals, 5) * 0.6)) if vals.size else 50
        self._lut = lut
        self._hue_deg = int((hue_cell * HUE_BIN + HUE_BIN / 2) * 2)  # OpenCV hue is half degrees
        self._last = Box(x0, y0, x1 - x0, y1 - y0)
        self._missed, self.note = 0, None
        self.confirmed = False
        return True

    def mask(self, frame: np.ndarray) -> np.ndarray:
        """Pixels of `frame` that have the learned colour (0 or 255), after a small closing of gaps."""
        if self._lut is None:
            return np.zeros(frame.shape[:2], np.uint8)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        belongs = self._lut[hsv[..., 0] // HUE_BIN, hsv[..., 1] // SAT_BIN]
        mask = (belongs & (hsv[..., 2] >= self._vmin)).astype(np.uint8) * 255
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    def update(self, frame: np.ndarray) -> Box | None:
        if self._lut is None or self._last is None:
            return None
        mask = self.mask(frame)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        lx, ly = self._last.x + self._last.w / 2, self._last.y + self._last.h / 2
        scale = 0.08 * frame.shape[1]  # distance (px) at which a blob's score halves
        best, best_score, best_contour = None, 0.0, None
        for c in contours:
            area = cv2.contourArea(c)
            if area < MIN_BLOB_AREA:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            dist = float(np.hypot(x + bw / 2 - lx, y + bh / 2 - ly))
            score = area / (1.0 + (dist / scale) ** 2)  # big and close to where it was
            if score > best_score:
                best, best_score, best_contour = Box(float(x), float(y), float(bw), float(bh)), score, c
        if best is not None:
            self._last, self._missed, self.confirmed = best, 0, True
            hull = cv2.convexHull(best_contour)  # type: ignore[arg-type]
            poly = cv2.approxPolyDP(hull, 1.5, True)
            self.shape = [(int(px), int(py)) for px, py in poly.reshape(-1, 2)]
            return best
        self._missed += 1
        self.confirmed = False
        if self._missed <= HOLD_FRAMES:  # brief gaps: hold the last box and shape
            return self._last
        self.shape = None
        return None


AI_STALE_SECONDS = 3.0  # drop a detection that no detector run has confirmed for this long
AI_MISS_LIMIT = 6  # consecutive detector runs finding nothing before the target is dropped
AI_STICKY_FACTOR = 0.6  # near where the target already is, accept scores down to this share of min_score
AI_NEAR = 1.5  # "near" = centre within this many box sizes (at least 40 px) of the previous box
AI_SIZE_RATIO = 3.5  # "similar size" = area within this factor (either way) of the box being followed
AI_OVERRIDE_FACTOR = 2.5  # a detection that does not fit what is followed must score this many times min_score
AI_OVERRIDE_MIN = 0.25  # ... and at least this much
AI_FOLLOW_SECONDS = 10.0  # the colour follower alone may keep the lock this long without any detection
FACE_LABELS = set(FACE_WORDS.values())  # parts of a face are followed by the detector itself, never by colour
OWN_OUTLINE_LABELS = {"hand"}  # the detector (hands.py) also returns the outline and is fast, so no colour following either
AI_FOLLOW_SIZE = 4.0  # the colour follower's box may be this many times bigger/smaller (area) than the detection
AI_FOLLOW_REACH = 4.0  # ... and, while detections are recent, within this many box sizes of it
AI_SWITCH_RUNS = 3  # a detection somewhere else must win this many detector runs in a row to replace the target


def safe_outline(frame: np.ndarray, box: Box) -> "list[tuple[int, int]] | None":
    try:
        return segment_outline(frame, box)
    except Exception:  # an outline is a nicety: the rectangle is always there
        return None


class AiTracker:
    """Finds the target by name (open-vocabulary detector, e.g. "pen"), no box needed.

    The detector is slow on a CPU, so it runs in a worker thread on the newest frame only and never
    delays the video. Between detections the colour follower keeps the box smooth (when the object
    has a distinctive colour); every new detection re-anchors it."""

    name = "ai"
    reacquires = True
    needs_selection = False
    retry_delay = 2.0  # seconds to wait after a detector error before trying again
    min_score = DEFAULT_MIN_SCORE

    def __init__(self, detector_factory: Callable[[], Detector] = RoutingDetector, prompt: str = "pen"):
        self._factory = detector_factory
        self.note: str | None = None
        self.prompt = ""
        self._classes: list[str] = []
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._submitted: np.ndarray | None = None  # newest frame waiting for the worker
        self._busy = False
        self._result: tuple[Box, float, str] | None = None  # newest detection, when it was made, its label
        self._fresh = False  # a detection arrived that update() has not used yet
        self._misses = 0
        self._outline: tuple[list[tuple[int, int]], Box] | None = None  # an outline cut from a detection, and that box
        self._generation = 0  # bumped on reset/prompt change so late worker results are ignored
        self._failed = False  # permanent failure (e.g. a missing library)
        self._follower = ColorTracker()
        self._following = False
        self._anchored_at = 0.0  # when the latest detection anchored the colour follower
        self._anchor_box: Box | None = None  # ... and where it was
        self._follower_ok = False  # the follower's box was used for the current frame
        self._challenger: tuple[Box, int] | None = None  # a detection elsewhere and how many runs in a row it won
        self._stats: dict = {"best_label": None, "best_score": None, "ms": None, "runs": 0}
        self.set_prompt(prompt)

    @property
    def detail(self) -> str | None:
        return ", ".join(self._classes)

    @property
    def label(self) -> str | None:
        """What the newest detection is ("face", "pen", ...)."""
        result = self._result
        return result[2] if result else None

    @property
    def shape(self) -> list[tuple[int, int]] | None:
        if self._following and self._follower_ok and self._follower.shape:
            return self._follower.shape
        # no colour to follow (a white cup): the outline cut out of the latest detection, which is also the box shown
        outline, result = self._outline, self._result
        if self._follower_ok or outline is None or result is None:
            return None
        points, was = outline  # the outline of an earlier detection, moved to where the object is now
        dx, dy = result[0].x + result[0].w / 2 - was.x - was.w / 2, result[0].y + result[0].h / 2 - was.y - was.h / 2
        if abs(dx) > was.w or abs(dy) > was.h:
            return None
        return [(int(px + dx), int(py + dy)) for px, py in points]

    @property
    def info(self) -> dict:
        """What the model scored in its latest run (even below the cut-off), for the UI."""
        with self._lock:
            return {**self._stats, "min_score": self.min_score}

    def configure(self, min_score: float | None = None) -> None:
        if min_score is not None:
            if not 0.01 <= min_score <= 0.9:
                raise ValueError("min_score must be between 0.01 and 0.9")
            self.min_score = min_score

    def set_prompt(self, text: str) -> None:
        words = parse_prompt(text)
        if not words:
            raise ValueError("type at least one word, e.g. pen")
        with self._lock:
            self._classes, self.prompt = words, ", ".join(words)
            self._stats.update(best_label=None, best_score=None)
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self._generation += 1
            self._result, self._fresh, self._misses = None, False, 0
            self._challenger, self._outline = None, None
        self._follower.reset()
        self._following = False

    def select(self, frame: np.ndarray, box: Box) -> bool:
        return False  # not used: this method finds the target by itself

    def close(self) -> None:
        self._stop.set()
        self._wake.set()

    def update(self, frame: np.ndarray) -> Box | None:
        if self._failed:
            return None
        self._ensure_worker()
        with self._lock:
            if not self._busy and self._submitted is None:
                self._submitted = frame  # newest frame only; frames in between are skipped
                self._wake.set()
            result, fresh = self._result, self._fresh
            self._fresh = False
        now = time.monotonic()
        if fresh and result is not None:
            # Colour following is for objects such as a pen, whose detector is slow. A face part is tiny, has no
            # colour of its own and its detector is fast: following its colour only finds clothes.
            use_colour = result[2] not in FACE_LABELS and result[2] not in OWN_OUTLINE_LABELS
            self._following = use_colour and self._follower.select(frame, result[0])
            self._anchor_box, self._anchored_at = result[0], result[1]
        detected_recently = result is not None and now - result[1] <= AI_STALE_SECONDS
        self._follower_ok = False
        if self._following:
            followed = self._follower.update(frame)
            if followed is not None and self._plausible_follow(followed, result, now):
                self._follower_ok = True
                # the colour is still seen: that alone keeps the lock for a while, even when the detector
                # misses (a pen in front of a face scores low). A held box needs a recent detection.
                if self._follower.confirmed and now - self._anchored_at <= AI_FOLLOW_SECONDS:
                    return followed
                if detected_recently:
                    return followed
        if detected_recently:
            return result[0]  # type: ignore[index]
        self._following = False
        return None

    def _plausible_follow(self, followed: Box, result, now: float) -> bool:
        """The colour follower must stay about the size of what was detected, and near it while detections are
        recent. Otherwise it has locked onto something else of the same colour (a big blob of clothing)."""
        ref = result[0] if result is not None else self._anchor_box
        if ref is None:
            return True
        ratio = (followed.w * followed.h) / max(ref.w * ref.h, 1.0)
        if not 1 / AI_FOLLOW_SIZE <= ratio <= AI_FOLLOW_SIZE:
            return False
        if result is not None and now - result[1] <= AI_STALE_SECONDS:
            reach = max(ref.w, ref.h, 40.0) * AI_FOLLOW_REACH
            if abs((followed.x + followed.w / 2) - (ref.x + ref.w / 2)) > reach or abs((followed.y + followed.h / 2) - (ref.y + ref.h / 2)) > reach:
                return False
        return True

    def _anchor(self) -> "Box | None":
        """What we currently follow: the colour follower's box, else the last detection."""
        return self._follower.current if self._following else (self._result[0] if self._result else None)

    @staticmethod
    def _fits(d, anchor: "Box | None") -> bool:
        """Is `d` (anything with x, y, w, h) close to `anchor` and of a similar size?"""
        if anchor is None:
            return False
        reach = max(anchor.w, anchor.h, 40.0) * AI_NEAR
        close = (
            abs((d.x + d.w / 2) - (anchor.x + anchor.w / 2)) <= reach
            and abs((d.y + d.h / 2) - (anchor.y + anchor.h / 2)) <= reach
        )
        ratio = (d.w * d.h) / max(anchor.w * anchor.h, 1.0)
        return close and 1 / AI_SIZE_RATIO <= ratio <= AI_SIZE_RATIO

    def _choose(self, found: list) -> "object | None":
        """Best acceptable detection. A detection that fits what we already follow (close by, similar size)
        counts down to a share of min_score, so a pen flickering around the cut-off is not dropped. One that
        does not fit (a nose next to the pen) must score clearly higher to take over. Among equals the one
        nearest to the current target wins (two eyes with the same score must not alternate).
        Caller holds the lock."""
        anchor = self._anchor()

        def acceptable(d) -> bool:
            if anchor is None or d.score >= max(AI_OVERRIDE_FACTOR * self.min_score, AI_OVERRIDE_MIN):
                return d.score >= self.min_score  # nothing to compare with, or convincingly strong
            return self._fits(d, anchor) and d.score >= self.min_score * AI_STICKY_FACTOR

        def rank(d):
            dist = 0.0 if anchor is None else abs(d.x + d.w / 2 - anchor.x - anchor.w / 2) + abs(d.y + d.h / 2 - anchor.y - anchor.h / 2)
            return (round(d.score * (1.5 if self._fits(d, anchor) else 1.0), 1), -dist)

        ok = [d for d in found if acceptable(d)]
        return max(ok, key=rank, default=None)

    def _confirm_switch(self, best) -> "object | None":
        """Detection scores differ between models, so a score alone cannot tell a false detection from the
        real thing: a face detector gives a false 'face' on a torso 0.6, far above any pen score. So anything
        that is not where the target is has to win several runs in a row before it replaces the target;
        until then the old target stays (and ages out as usual if it is really gone). Caller holds the lock."""
        anchor = self._anchor()
        if anchor is None or self._fits(best, anchor):
            self._challenger = None
            return best
        box = Box(best.x, best.y, best.w, best.h)
        previous = self._challenger
        wins = previous[1] + 1 if previous is not None and self._fits(box, previous[0]) else 1
        self._challenger = (box, wins)
        if wins >= AI_SWITCH_RUNS:
            self._challenger = None
            return best
        return None

    # -- worker thread --
    def _ensure_worker(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._work, name="ai-detector", daemon=True)
            self._thread.start()

    def _work(self) -> None:
        detector: Detector | None = None
        while not self._stop.is_set():
            self._wake.wait(0.5)
            with self._lock:
                frame, classes, gen = self._submitted, list(self._classes), self._generation
                self._submitted = None
                if frame is None:
                    self._wake.clear()
                    continue
                self._busy = True
                self._wake.clear()
            found, elapsed_ms = None, None
            try:
                if detector is None:
                    self.note = "loading the detector (a model may be downloaded the first time)..."
                    detector = self._factory()
                started = time.monotonic()
                found = detector.detect(frame, classes)
                elapsed_ms = (time.monotonic() - started) * 1000
                self.note = getattr(detector, "warning", None)  # e.g. faces work but a word is not in the list
            except ImportError as exc:
                self.note, self._failed = str(exc), True  # no point retrying
            except ModelNeeded as exc:  # waiting for the user's OK in the web app
                self.note = str(exc)
                self._stop.wait(self.retry_delay)
            except Exception as exc:  # model download/load problems, odd frames, ...
                self.note = f"AI detector error: {str(exc).splitlines()[0] if str(exc) else type(exc).__name__}"
                self._stop.wait(self.retry_delay)
            cut = None
            with self._lock:
                self._busy = False
                if found is not None:
                    top = max(found, key=lambda d: d.score, default=None)
                    self._stats.update(
                        best_label=top.label if top else None,
                        best_score=round(top.score, 3) if top else None,
                        ms=round(elapsed_ms) if elapsed_ms is not None else None,
                        runs=self._stats["runs"] + 1,
                    )
                if found is not None and gen == self._generation:
                    best = self._choose(found)
                    if best is not None:
                        best = self._confirm_switch(best)
                    if best is not None:
                        box = Box(best.x, best.y, best.w, best.h)
                        self._result = (box, time.monotonic(), best.label)
                        cut = None if best.label in FACE_LABELS else (box, gen, getattr(best, "outline", None))
                        self._fresh, self._misses = True, 0
                    else:
                        self._misses += 1
                        if self._misses >= AI_MISS_LIMIT:
                            self._result = None
            if cut is not None:  # cut the object out of its box (colour, else GrabCut, ~0.1 s) outside the lock
                outline = list(cut[2]) if cut[2] else safe_outline(frame, cut[0])  # a detector's own outline first
                with self._lock:
                    if cut[1] == self._generation:
                        self._outline = (outline, cut[0]) if outline else None
            if self._failed:
                return


def _auto_tracker() -> Tracker:
    from .autopick import AutoPenTracker  # noqa: PLC0415 (it imports this module)

    return AutoPenTracker()


METHODS: dict[str, Callable[[], Tracker]] = {"color": ColorTracker, "lock": LockTracker, "ai": AiTracker, "auto": _auto_tracker}


# ---------------------------------------------------------------- service

SCAN_MIN_SCORE = 0.35  # one-shot scan: faces score 0.5+, YOLOX objects 0.3-0.9
SCAN_MAX_ITEMS = 12
SCAN_SEGMENT_ITEMS = 3  # only the best items are cut out (GrabCut costs about 0.1 s each; the scan repeats continuously)


class NoPictureError(RuntimeError):
    """A scan was requested before any camera picture arrived."""


def merge_overlapping(found: list, iou: float = 0.5) -> list:
    """Drop duplicates: of detections with the same label that overlap strongly, keep the best-scoring one."""
    kept: list = []
    for label in sorted({d.label for d in found}):
        group = [d for d in found if d.label == label]
        keep = cv2.dnn.NMSBoxes([[d.x, d.y, d.w, d.h] for d in group], [d.score for d in group], 0.0, iou)
        kept += [group[int(i)] for i in np.array(keep).reshape(-1)]
    return sorted(kept, key=lambda d: -d.score)

@dataclass(frozen=True)
class RobocopFrame:
    seq: int
    ts: float
    jpeg: bytes
    width: int
    height: int
    state: str  # no_target | locked | lost
    box: Box | None
    shape: tuple[tuple[int, int], ...] | None = None  # outline polygon when the method knows it
    emotion: dict | None = None  # {label, score, scores} for a face target while emotion reading is on


class RobocopService:
    def __init__(
        self,
        camera_factory: Callable[[int], VisibleCamera] = VisibleCamera,
        tracker_factories: dict[str, Callable[[], Tracker]] | None = None,
        mirror: bool = False,
        emotion_classifier: EmotionClassifier | None = None,
        scanner: Detector | None = None,
        segmenter: Callable[[np.ndarray, Box], list | None] | None = None,
    ):
        self._camera_factory = camera_factory
        self._factories = tracker_factories or METHODS
        self._method = next(iter(self._factories))
        self._tracker: Tracker = self._factories[self._method]()
        self._lock = threading.Lock()
        self._frame: RobocopFrame | None = None
        self._seq = 0
        self._state = "stopped"  # stopped | connecting | streaming | disconnected
        self._error: str | None = None
        self._index: int | None = None
        self._fps = 0.0
        self._target_state = "no_target"
        self._note: str | None = None
        self._prompt = "face"  # what the AI method looks for
        self._emotion_enabled = False  # read the expression of a face target
        self._emotion = emotion_classifier or EmotionClassifier()
        self._smoother = EmotionSmoother()
        self._adjuster = EmotionAdjuster()
        self._calibration: Calibration | None = None  # collecting the resting face right now
        self._emotion_note: str | None = None
        self._scanner: Detector = scanner or RoutingDetector()  # for one-shot scans (Terminator mode)
        self._segmenter = segmenter or segment_outline  # outline of a found object, for the Terminator mesh
        self._scan_lock = threading.Lock()
        self._scan_frame: np.ndarray | None = None  # newest picture, as displayed (mirror applied)
        self._ai: dict = {}  # min_score chosen in the UI, re-applied when the method is switched
        self._mirror = mirror  # flip the camera image left-right (selfie view)
        self._pending: tuple[float, float, float, float] | None = None  # normalized box
        self._clear = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # -- camera lifecycle --
    def start_camera(self, index: int) -> None:
        self.stop()
        with self._lock:
            self._index, self._frame, self._error = index, None, None
            self._target_state, self._pending, self._clear = "no_target", None, True
            self._state = "connecting"
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="robocop", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
            self._thread = None
        with self._lock:
            self._state, self._frame, self._index = "stopped", None, None
            self._scan_frame = None
            self._target_state = "no_target"

    # -- target control --
    def select_target(self, x: float, y: float, w: float, h: float) -> None:
        """Normalized (0..1) box relative to the image; applied on the next frame."""
        if not (0 <= x < 1 and 0 <= y < 1 and 0 < w <= 1 and 0 < h <= 1):
            raise ValueError("box must be inside the image (values 0..1, w and h > 0)")
        with self._lock:
            if not getattr(self._tracker, "needs_selection", True):
                raise ValueError("this method finds the target by itself, no box needed")
            self._pending, self._clear = (x, y, w, h), False

    def clear_target(self) -> None:
        with self._lock:
            self._pending, self._clear = None, True

    def set_mirror(self, mirror: bool) -> None:
        """Flip the image left-right. A locked target would be on the wrong side, so it is cleared."""
        with self._lock:
            if mirror != self._mirror:
                self._mirror = mirror
                self._pending, self._clear = None, True

    def set_method(self, name: str) -> None:
        if name not in self._factories:
            raise ValueError(f"unknown method {name!r}, choose from {sorted(self._factories)}")
        with self._lock:
            old = self._tracker
            self._method = name
            self._tracker = self._factories[name]()
            if hasattr(self._tracker, "set_prompt"):
                self._tracker.set_prompt(self._prompt)  # type: ignore[attr-defined]
            if hasattr(self._tracker, "configure"):
                self._tracker.configure(**self._ai)  # type: ignore[attr-defined]
            self._pending, self._clear = None, True
            self._note = None
        if hasattr(old, "close"):
            old.close()  # type: ignore[attr-defined]  (stops the AI worker thread)

    def enable_emotion(self, enabled: bool) -> None:
        """Read the facial expression of a face target. Switching it on selects the AI method looking
        for "face" (the expression is read from the face the detector finds)."""
        with self._lock:
            self._emotion_enabled = enabled
            method = self._method
            words = parse_prompt(self._prompt)
        if not enabled:
            self._smoother.reset()
            self._emotion_note = None
            return
        if method != "ai" and "ai" in self._factories:
            self.set_method("ai")
        if "face" not in words:
            self.set_prompt("face")
        self._emotion.start_loading()

    def configure_emotion(self, sensitivity: float | None = None) -> None:
        if sensitivity is not None:
            self._adjuster.set_sensitivity(sensitivity)

    def calibrate_emotion(self) -> None:
        """Learn the resting face: keep a neutral expression for about a second and a half."""
        self._calibration = Calibration()

    def clear_emotion_calibration(self) -> None:
        self._calibration = None
        self._adjuster.baseline = None

    def scan(self, words: str, min_score: float = SCAN_MIN_SCORE) -> dict:
        """Look for `words` (comma separated, e.g. "face" or "face, cup") ONCE in the newest picture and
        return everything found, best first. Coordinates are in pixels of that picture, which is the one
        the stream shows (mirror applied). Nothing is tracked afterwards."""
        classes = parse_prompt(words)
        if not classes:
            raise ValueError("type at least one word, e.g. face")
        frame = self._scan_frame
        if frame is None:
            raise NoPictureError("no picture yet: choose a camera first")
        with self._scan_lock:  # one scan at a time (the models are not thread safe)
            found = self._scanner.detect(frame, classes)
            warning = getattr(self._scanner, "warning", None)
        items = merge_overlapping([d for d in found if d.score >= min_score])[:SCAN_MAX_ITEMS]
        h, w = frame.shape[:2]
        return {
            "width": w,
            "height": h,
            "ts": time.time(),
            "words": classes,
            "note": warning,
            "items": [
                {
                    "label": d.label, "score": round(d.score, 3), "x": d.x, "y": d.y, "w": d.w, "h": d.h,
                    "outline": self._outline(frame, d) if i < SCAN_SEGMENT_ITEMS or getattr(d, "outline", None) else None,
                }
                for i, d in enumerate(items)
            ],
        }

    def _outline(self, frame: np.ndarray, d) -> list[list[int]] | None:
        """The object's real boundary as [[x, y], ...] in picture pixels, or None (the rectangle is kept).
        Faces have no outline: they are marked with a globe inside their box."""
        if d.label in FACE_LABELS:
            return None
        if getattr(d, "outline", None):  # the detector knows it (hands)
            return [[int(x), int(y)] for x, y in d.outline]
        try:
            points = self._segmenter(frame, Box(d.x, d.y, d.w, d.h))
        except Exception:  # a failed cut-out must never fail the scan
            return None
        return [[int(x), int(y)] for x, y in points] if points else None

    def configure_ai(self, min_score: float | None = None) -> None:
        """Cut-off score of the AI method."""
        with self._lock:
            tracker = self._tracker
            if hasattr(tracker, "configure"):
                tracker.configure(min_score=min_score)  # type: ignore[attr-defined]  (validates)
            if min_score is not None:
                self._ai["min_score"] = min_score

    def set_prompt(self, text: str) -> None:
        """What the AI method looks for, e.g. "pen" or "pen, scissors"."""
        words = parse_prompt(text)
        if not words:
            raise ValueError("type at least one word, e.g. pen")
        with self._lock:
            self._prompt = ", ".join(words)
            if hasattr(self._tracker, "set_prompt"):
                self._tracker.set_prompt(self._prompt)  # type: ignore[attr-defined]

    # -- access --
    def latest(self) -> RobocopFrame | None:
        with self._lock:
            return self._frame

    def status(self) -> dict:
        with self._lock:
            f = self._frame
            return {
                "state": self._state,
                "error": self._error,
                "camera_index": self._index,
                "fps": round(self._fps, 1),
                "width": f.width if f else None,
                "height": f.height if f else None,
                "method": self._method,
                "methods": sorted(self._factories),
                "tracker": self._tracker.detail,
                "target": self._target_state,
                "note": self._note or (self._emotion_note if self._emotion_enabled else None),
                "emotion": {
                    "enabled": self._emotion_enabled,
                    "ready": self._emotion.ready,
                    "error": self._emotion.error,
                    "sensitivity": self._adjuster.sensitivity,
                    "calibrated": self._adjuster.baseline is not None,
                    "calibrating": self._calibration is not None,
                },
                "needs_selection": getattr(self._tracker, "needs_selection", True),
                "prompt": self._prompt,
                "words": sorted(set(FACE_WORDS.values()) | {"hand"}) + OBJECT_WORDS,  # what the AI method can find
                "ai": getattr(self._tracker, "info", None),
                "mirror": self._mirror,
            }

    def _read_emotion(self, frame: np.ndarray, tracker, box: Box | None) -> dict | None:
        """Expression of the face being tracked (nothing for other targets)."""
        if box is None or getattr(tracker, "label", None) != "face":
            self._smoother.reset()
            self._emotion_note = None
            return None
        if not self._emotion.ready:
            self._emotion.start_loading()
            self._emotion_note = (
                f"emotion model: {self._emotion.error}" if self._emotion.error
                else "loading the emotion model..."
            )
            return None
        self._emotion_note = None
        try:
            scores = self._emotion.classify(frame, box)
        except Exception as exc:
            self._emotion_note = f"emotion error: {exc}"
            return None
        if not scores:
            return None
        calibration = self._calibration
        if calibration is not None:  # collecting the resting face from the model's raw output
            calibration.add(scores)
            self._emotion_note = f"calibrating: keep a neutral face ({calibration._n}/{calibration.frames})"
            if calibration.done:
                self._adjuster.baseline = calibration.baseline()
                self._calibration = None
                self._emotion_note = None
        smoothed = self._smoother.update(scores)
        return self._adjuster.apply(smoothed["scores"])

    # -- internals --
    def _set(self, state: str, error: str | None = None) -> None:
        with self._lock:
            self._state, self._error = state, error

    def _run(self) -> None:
        index = self._index
        while not self._stop.is_set():
            try:
                with self._camera_factory(index) as cam:  # type: ignore[arg-type]
                    self._set("streaming")
                    self._loop(cam)
            except Exception as exc:
                self._set("disconnected", str(exc))
                self._stop.wait(RECONNECT_DELAY)
                self._set("connecting")

    def _loop(self, cam: VisibleCamera) -> None:
        last = time.monotonic()
        while not self._stop.is_set():
            self._process(cam.read())
            now = time.monotonic()
            inst = 1.0 / max(now - last, 1e-6)
            last = now
            self._fps = inst if self._fps == 0 else 0.9 * self._fps + 0.1 * inst

    def _process(self, frame: np.ndarray) -> None:
        with self._lock:
            pending, clear, tracker = self._pending, self._clear, self._tracker
            mirror = self._mirror
            self._pending, self._clear = None, False
        if mirror:
            frame = cv2.flip(frame, 1)  # before tracking and encoding: everything shares one view
        self._scan_frame = frame
        h, w = frame.shape[:2]
        if clear:
            tracker.reset()
            self._target_state, self._note = "no_target", None
        auto = not getattr(tracker, "needs_selection", True)
        if pending and not auto:
            px, py, pw, ph = pending
            box = Box(px * w, py * h, pw * w, ph * h)
            ok = box.w >= 4 and box.h >= 4 and tracker.select(frame, box)
            self._target_state = "locked" if ok else "no_target"
            self._note = None if ok else (tracker.note or "could not lock on that box")
        box_out: Box | None = None
        if auto or self._target_state == "locked" or (self._target_state == "lost" and tracker.reacquires):
            box_out = tracker.update(frame)
            inside = box_out is not None and 0 <= box_out.x + box_out.w / 2 < w and 0 <= box_out.y + box_out.h / 2 < h
            # automatic methods have nothing to "lose": no detection simply means no target yet
            self._target_state = "locked" if inside else ("no_target" if auto else "lost")
            if auto:
                self._note = tracker.note
            if not inside:
                box_out = None
        shape = getattr(tracker, "shape", None) if box_out is not None else None
        emotion = self._read_emotion(frame, tracker, box_out) if self._emotion_enabled else None
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok:
            return
        with self._lock:
            self._seq += 1
            self._frame = RobocopFrame(
                self._seq, time.time(), buf.tobytes(), w, h, self._target_state, box_out,
                tuple(shape) if shape else None,
                emotion,
            )
