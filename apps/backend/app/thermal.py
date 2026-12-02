"""Split a raw P2 Pro frame, decode temperatures, apply colormaps.

Raw frame: 256x384 YUY2 (2 bytes per pixel). Top 192 rows are the camera's own
image, bottom 192 rows hold 16-bit little-endian raw temperature values.
"""
from dataclasses import dataclass

import cv2
import numpy as np

WIDTH = 256
HEIGHT = 384
HALF = HEIGHT // 2  # 192
FRAME_BYTES = WIDTH * HEIGHT * 2

# The film's thermal palette. Measured from the clip (reference/predator): from a pale hot core outward the bands run
# pale -> pink -> red -> orange -> yellow -> green -> cyan -> blue -> navy -> black, with HARD edges between them.
# The clip itself is dim (its brightest luma is about half of full scale), so the hues and the order are taken from it
# and the brightness is set here to be vivid on a screen. (RGB, share of the range), coldest first.
PREDATOR_BANDS = [
    ((0, 0, 0), 5),
    ((4, 8, 72), 6),  # navy
    ((8, 22, 130), 7),
    ((10, 40, 190), 7),  # blue
    ((6, 60, 250), 9),  # bright blue: the commonest band in the film
    ((16, 100, 250), 7),  # azure
    ((28, 148, 246), 7),  # sky
    ((40, 190, 235), 6),  # cyan
    ((30, 175, 120), 5),  # sea green
    ((40, 175, 60), 5),  # green
    ((150, 200, 40), 4),  # lime
    ((235, 215, 30), 5),  # yellow
    ((250, 140, 15), 5),  # orange
    ((235, 40, 20), 6),  # red
    ((200, 20, 90), 4),  # crimson
    ((235, 80, 190), 4),  # pink
    ((235, 225, 240), 5),  # pale hot core
]


def build_band_lut(bands: list[tuple[tuple[int, int, int], float]]) -> np.ndarray:
    """A 256-entry BGR lookup table of hard-edged colour bands with the given relative widths."""
    edges = np.cumsum([w for _, w in bands]) / sum(w for _, w in bands)
    lut = np.zeros((256, 1, 3), np.uint8)
    for i in range(256):
        band = int(np.searchsorted(edges, (i + 0.5) / 256))
        r, g, b = bands[min(band, len(bands) - 1)][0]
        lut[i, 0] = (b, g, r)
    return lut


CUSTOM_LUTS = {"predator": build_band_lut(PREDATOR_BANDS)}

COLORMAPS = {
    "inferno": cv2.COLORMAP_INFERNO,
    "jet": cv2.COLORMAP_JET,
    "hot": cv2.COLORMAP_HOT,
    "bone": cv2.COLORMAP_BONE,
    "turbo": cv2.COLORMAP_TURBO,
    "plasma": cv2.COLORMAP_PLASMA,
}


COLORMAP_NAMES = tuple(sorted({*COLORMAPS, *CUSTOM_LUTS}))


@dataclass(frozen=True)
class Stats:
    min_c: float
    max_c: float
    center_c: float
    min_xy: tuple[int, int]  # (x, y)
    max_xy: tuple[int, int]


def to_yuy2(frame: np.ndarray) -> np.ndarray:
    """Normalize any capture result to a (384, 256, 2) uint8 array."""
    arr = np.asarray(frame)
    if arr.dtype != np.uint8 or arr.nbytes != FRAME_BYTES:
        raise ValueError(
            f"not a raw P2 Pro frame: dtype={arr.dtype} nbytes={arr.nbytes} "
            f"(expected uint8, {FRAME_BYTES})"
        )
    return arr.reshape(HEIGHT, WIDTH, 2)


def split_frame(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (gray image uint8 192x256, raw temperature uint16 192x256)."""
    yuy2 = to_yuy2(frame)
    gray = np.ascontiguousarray(yuy2[:HALF, :, 0])  # Y channel of the top half
    raw = (
        np.ascontiguousarray(yuy2[HALF:])
        .reshape(-1)
        .view("<u2")
        .reshape(HALF, WIDTH)
    )
    return gray, raw


def raw_to_celsius(raw: np.ndarray, offset: float = 0.0) -> np.ndarray:
    """Approximate conversion: raw / 64 - 273.15 (+ user offset). Returns float32."""
    return (raw.astype(np.float32) / 64.0 - 273.15 + offset).astype(np.float32)


def compute_stats(temp_c: np.ndarray) -> Stats:
    min_idx = np.unravel_index(int(np.argmin(temp_c)), temp_c.shape)
    max_idx = np.unravel_index(int(np.argmax(temp_c)), temp_c.shape)
    h, w = temp_c.shape
    return Stats(
        min_c=float(temp_c[min_idx]),
        max_c=float(temp_c[max_idx]),
        center_c=float(temp_c[h // 2, w // 2]),
        min_xy=(int(min_idx[1]), int(min_idx[0])),
        max_xy=(int(max_idx[1]), int(max_idx[0])),
    )


def colorize(
    temp_c: np.ndarray,
    colormap: str = "inferno",
    vmin: float | None = None,
    vmax: float | None = None,
) -> np.ndarray:
    """Map temperatures to a BGR image. vmin/vmax None means auto range."""
    if colormap not in COLORMAP_NAMES:
        raise ValueError(f"unknown colormap {colormap!r}, choose from {list(COLORMAP_NAMES)}")
    lo = float(temp_c.min()) if vmin is None else vmin
    hi = float(temp_c.max()) if vmax is None else vmax
    span = max(hi - lo, 1e-3)
    norm = np.clip((temp_c - lo) / span, 0.0, 1.0)
    gray8 = (norm * 255.0).astype(np.uint8)
    if colormap in CUSTOM_LUTS:
        return cv2.LUT(cv2.merge([gray8, gray8, gray8]), CUSTOM_LUTS[colormap])
    return cv2.applyColorMap(gray8, COLORMAPS[colormap])
