"""Cut an object out of its detection box and return its outline (for the Terminator mesh).

A detector gives a rectangle. To mark an object on its real boundary, as Robocop mode shows a pen, the pixels of the
object have to be found inside that rectangle:

1. By colour, when the object has a colour of its own: the colour that sets the box apart from its surroundings
   (the same learning as the Colour method; a skin-coloured background is ignored), taken over the picture and cut
   to the box.
2. Otherwise with GrabCut (OpenCV): it separates what is inside the box from the background around it, with no
   model and no extra install.

Both can fail (a plain object on a plain background, a box that is wrong); then the result is None and the caller
keeps the rectangle.
"""
import cv2
import numpy as np

INFLATE = 0.12  # the object may reach this far beyond the detection box
MIN_FILL, MAX_FILL = 0.04, 0.95  # a believable object covers this share of its box (outside it: failed)
MAX_POINTS = 80
GRABCUT_SIDE = 160  # the box region is shrunk to this many pixels (long side) for speed
GRABCUT_ITERATIONS = 4
GRABCUT_MARGIN = 0.15  # background shown to GrabCut around the box

Point = tuple[int, int]


def _polygon(mask: np.ndarray, box_area: float) -> list[Point] | None:
    """Outline of the largest blob in `mask`, or None when it does not look like the object."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    biggest = max(contours, key=cv2.contourArea)
    fill = cv2.contourArea(biggest) / max(box_area, 1.0)
    if not MIN_FILL <= fill <= MAX_FILL:
        return None
    eps = 0.008 * cv2.arcLength(biggest, True)
    poly = cv2.approxPolyDP(biggest, eps, True)
    while len(poly) > MAX_POINTS:
        eps *= 1.4
        poly = cv2.approxPolyDP(biggest, eps, True)
    points = [(int(x), int(y)) for x, y in poly.reshape(-1, 2)]
    return points if len(points) >= 3 else None


def _clip(frame: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> tuple[int, int, int, int]:
    h, w = frame.shape[:2]
    return max(0, int(x0)), max(0, int(y0)), min(w, int(x1)), min(h, int(y1))


def colour_outline(frame: np.ndarray, box) -> list[Point] | None:
    """Outline by the object's own colour, or None if nothing in the box stands out from its surroundings."""
    from .robocop import ColorTracker  # here, not at the top: robocop imports this module

    tracker = ColorTracker()
    if not tracker.select(frame, box):
        return None
    mask = tracker.mask(frame)
    x0, y0, x1, y1 = _clip(frame, box.x - INFLATE * box.w, box.y - INFLATE * box.h,
                           box.x + box.w * (1 + INFLATE), box.y + box.h * (1 + INFLATE))
    keep = np.zeros_like(mask)
    keep[y0:y1, x0:x1] = mask[y0:y1, x0:x1]
    return _polygon(keep, box.w * box.h)


def grabcut_outline(frame: np.ndarray, box) -> list[Point] | None:
    """Outline by separating the box content from the background around it."""
    rx0, ry0, rx1, ry1 = _clip(frame, box.x - GRABCUT_MARGIN * box.w, box.y - GRABCUT_MARGIN * box.h,
                               box.x + box.w * (1 + GRABCUT_MARGIN), box.y + box.h * (1 + GRABCUT_MARGIN))
    roi = frame[ry0:ry1, rx0:rx1]
    if roi.shape[0] < 8 or roi.shape[1] < 8:
        return None
    scale = min(1.0, GRABCUT_SIDE / max(roi.shape[:2]))
    small = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else roi.copy()
    sh, sw = small.shape[:2]
    rx, ry = int((box.x - rx0) * scale), int((box.y - ry0) * scale)
    rw, rh = max(2, int(box.w * scale)), max(2, int(box.h * scale))
    rx, ry = max(1, rx), max(1, ry)
    rw, rh = min(rw, sw - rx - 1), min(rh, sh - ry - 1)
    if rw < 2 or rh < 2 or rw >= sw - 1 and rh >= sh - 1:
        return None  # no background around the box to learn from
    mask = np.zeros((sh, sw), np.uint8)
    try:
        cv2.grabCut(small, mask, (rx, ry, rw, rh), np.zeros((1, 65)), np.zeros((1, 65)), GRABCUT_ITERATIONS, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None
    fg = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg = cv2.morphologyEx(cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel), cv2.MORPH_CLOSE, kernel)
    if scale < 1.0:
        fg = cv2.resize(fg, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST)
    full = np.zeros(frame.shape[:2], np.uint8)
    full[ry0:ry1, rx0:rx1] = fg
    return _polygon(full, box.w * box.h)


def segment_outline(frame: np.ndarray, box) -> list[Point] | None:
    """The object's outline in pixels of `frame` (colour first, GrabCut as a fallback), or None."""
    return colour_outline(frame, box) or grabcut_outline(frame, box)
