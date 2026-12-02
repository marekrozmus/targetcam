"""Robocop's "auto" method: show a pen (or pencil, marker...) to the camera and hold it still, no box needed.

How it finds it, with no AI model:
  1. The camera sees the same background for a while; a slowly adapting average of it is the "background".
  2. Whatever differs from the background is the foreground (a hand, an arm, something held up).
  3. Thin parts of the foreground are cut out: foreground minus its own morphological opening. A hand is wide
     and stays, a pen is narrow and is what is left.
  4. Of those, the pieces that are long and straight (a high length-to-width ratio, almost rectangular) are pen
     candidates. Fingers are shorter and wider and mostly fail this.
  5. A candidate that stays in the same place for a moment (`HOLD_FRAMES`) is locked. From then on the usual
     trackers follow it: the colour follower when the pen has a colour of its own, else an OpenCV tracker.

It is a heuristic: a busy or changing background, a pen pointing at the camera or another long thin thing
can fool it. The user can always switch to the Colour or Lock method and draw a box.
"""
import cv2
import numpy as np

from .robocop import Box, ColorTracker, LockTracker

WARMUP_FRAMES = 12  # learn the background before looking for anything
BG_RATE = 0.03  # how fast the background follows slow changes (lighting) while nothing is being held
DIFF_THRESHOLD = 28  # grey levels a pixel must differ from the background to count as foreground
MAX_WIDTH = 0.045  # a pen is at most this share of the picture width thick ...
MIN_LENGTH = 0.09  # ... and at least this share long
MIN_ASPECT = 4.5  # length / thickness
MIN_FILL = 0.55  # the piece fills at least this much of its rotated bounding rectangle (straight, not curved)
MAX_CANDIDATE_AREA = 0.04  # a piece larger than this share of the picture is not a pen
HOLD_FRAMES = 14  # the same candidate for this many frames in a row locks (about half a second)
SAME_SPOT = 0.05  # "same place" = centre within this share of the picture width
SAME_ANGLE = 18.0  # degrees
LOST_FRAMES = 25  # frames with no follower box before the lock is given up and searching restarts


def thin_parts(foreground: np.ndarray, max_width: int) -> np.ndarray:
    """Pixels of `foreground` that belong to structures narrower than about `max_width`."""
    k = max(3, int(max_width * 1.6) | 1)
    wide = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    thin = cv2.subtract(foreground, wide)
    return cv2.morphologyEx(thin, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # edge crumbs of the wide parts


def pen_candidates(foreground: np.ndarray) -> list[tuple[float, float, float, float, np.ndarray]]:
    """Long thin straight pieces: (centre x, centre y, angle, length, contour), longest first."""
    h, w = foreground.shape[:2]
    thin = thin_parts(foreground, int(MAX_WIDTH * w))
    thin = cv2.morphologyEx(thin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    contours, _ = cv2.findContours(thin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < 30 or area > MAX_CANDIDATE_AREA * w * h:
            continue
        (cx, cy), (rw, rh), angle = cv2.minAreaRect(c)
        length, thick = max(rw, rh), max(1.0, min(rw, rh))
        if length < MIN_LENGTH * w or thick > MAX_WIDTH * w or length / thick < MIN_ASPECT:
            continue
        if area / (rw * rh + 1e-9) < MIN_FILL:
            continue
        if rw < rh:
            angle += 90.0
        found.append((cx, cy, angle % 180.0, length, c))
    return sorted(found, key=lambda f: -f[3])


def _angle_gap(a: float, b: float) -> float:
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


class AutoPenTracker:
    """Finds a pen shown to the camera by itself (see the module text). Same interface as the other trackers."""

    name = "auto"
    reacquires = True
    needs_selection = False
    note: str | None = None

    def __init__(self) -> None:
        self._follower: ColorTracker | LockTracker | None = None
        self._backend: str | None = None
        self.shape: list[tuple[int, int]] | None = None
        self.reset()

    @property
    def detail(self) -> str | None:
        return self._backend

    def reset(self) -> None:
        self._bg: np.ndarray | None = None
        self._frames = 0
        self._streak = 0
        self._cand: tuple[float, float, float] | None = None  # centre x, y, angle of the candidate being watched
        self._follower = None
        self._backend = None
        self._missed = 0
        self.shape = None
        self.note = "learning the background... keep the picture still"

    def select(self, frame: np.ndarray, box: Box) -> bool:  # never called: no box is drawn for this method
        return False

    # -- internals --
    def _foreground(self, picture: np.ndarray) -> np.ndarray:
        assert self._bg is not None
        diff = cv2.absdiff(picture, cv2.convertScaleAbs(self._bg)).max(axis=2)  # biggest change in any colour channel
        return (diff > DIFF_THRESHOLD).astype(np.uint8) * 255

    def _lock(self, frame: np.ndarray, box: Box, pen: np.ndarray) -> bool:
        colour = ColorTracker()
        if colour.select(frame, box, pen):
            self._follower, self._backend = colour, colour.detail and "colour"
            return True
        lock = LockTracker()  # a black or white pen has no colour of its own to follow
        if lock.select(frame, box):
            self._follower, self._backend = lock, lock.detail
            return True
        return False

    def update(self, frame: np.ndarray) -> Box | None:
        if self._follower is not None:
            box = self._follower.update(frame)
            if box is not None:
                self._missed = 0
                self.shape = getattr(self._follower, "shape", None)
                self.note = None
                return box
            self._missed += 1
            if self._missed < LOST_FRAMES and isinstance(self._follower, ColorTracker):
                return None  # the colour may come back; keep the lock a little longer
            self.reset()
            self.note = "lost it: show the pen again and hold it still"
            self._bg = None  # re-learn: the scene may have changed while it was held up
            return None

        gray = cv2.GaussianBlur(frame, (5, 5), 0)  # colour, not grey: a red pen on a grey desk is equally bright
        if self._bg is None or gray.shape != self._bg.shape:
            self._bg, self._frames = gray.astype(np.float32), 0
            return None
        self._frames += 1
        if self._frames < WARMUP_FRAMES:
            cv2.accumulateWeighted(gray, self._bg, 0.3)  # settle quickly at the start
            return None
        fg = self._foreground(gray)
        candidates = pen_candidates(fg)
        if not candidates:
            self._streak, self._cand = 0, None
            cv2.accumulateWeighted(gray, self._bg, BG_RATE)  # nothing held up: follow slow lighting changes
            self.note = "show a pen (or pencil) to the camera and hold it still"
            return None
        cx, cy, angle, _, contour = candidates[0]
        w = frame.shape[1]
        if (
            self._cand is not None
            and np.hypot(cx - self._cand[0], cy - self._cand[1]) <= SAME_SPOT * w
            and _angle_gap(angle, self._cand[2]) <= SAME_ANGLE
        ):
            self._streak += 1
        else:
            self._streak = 1
        self._cand = (cx, cy, angle)
        if self._streak < HOLD_FRAMES:
            self.note = "hold it still..."
            return None
        x, y, bw, bh = cv2.boundingRect(contour)
        pen = np.zeros(frame.shape[:2], np.uint8)
        cv2.drawContours(pen, [contour], -1, 255, cv2.FILLED)
        pen = cv2.dilate(pen, np.ones((3, 3), np.uint8))  # the pen's own pixels, not the box around a slanted pen
        box = Box(float(x), float(y), float(bw), float(bh))
        if not self._lock(frame, box, pen):
            self._streak = 0
            self.note = "found something pen-like but could not lock on it"
            return None
        self.note = None
        self._missed = 0
        if self._follower is not None and getattr(self._follower, "shape", None) is None:
            self.shape = [(int(px), int(py)) for px, py in cv2.boxPoints(cv2.minAreaRect(contour))]
        return box
