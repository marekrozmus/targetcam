import numpy as np
import pytest

from app.thermal import (
    FRAME_BYTES, HALF, WIDTH, colorize, compute_stats, raw_to_celsius, split_frame,
)


def make_frame(raw16: np.ndarray, gray_val: int = 100) -> np.ndarray:
    """Build a synthetic (1, N) uint8 frame like MSMF returns."""
    top = np.zeros((HALF, WIDTH, 2), np.uint8)
    top[..., 0] = gray_val
    top[..., 1] = 128
    bottom = raw16.astype("<u2").view(np.uint8).reshape(HALF, WIDTH, 2)
    return np.concatenate([top, bottom]).reshape(1, FRAME_BYTES)


def test_split_roundtrip():
    raw = np.arange(HALF * WIDTH, dtype=np.uint32).reshape(HALF, WIDTH).astype(np.uint16)
    gray, out = split_frame(make_frame(raw, gray_val=77))
    assert gray.shape == (HALF, WIDTH) and (gray == 77).all()
    assert out.dtype == np.uint16 and np.array_equal(out, raw)


def test_rejects_wrong_size():
    with pytest.raises(ValueError):
        split_frame(np.zeros(100, np.uint8))


def test_celsius_conversion():
    raw = np.array([[(20 + 273.15) * 64]], dtype=np.float64).astype(np.uint16)
    assert raw_to_celsius(raw)[0, 0] == pytest.approx(20.0, abs=0.02)
    assert raw_to_celsius(raw, offset=1.5)[0, 0] == pytest.approx(21.5, abs=0.02)


def test_stats_positions():
    temp = np.full((HALF, WIDTH), 20.0, np.float32)
    temp[10, 30] = 40.0
    temp[150, 200] = 5.0
    s = compute_stats(temp)
    assert s.max_xy == (30, 10) and s.max_c == 40.0
    assert s.min_xy == (200, 150) and s.min_c == 5.0
    assert s.center_c == 20.0


def test_colorize_shape_and_range():
    temp = np.linspace(0, 40, HALF * WIDTH, dtype=np.float32).reshape(HALF, WIDTH)
    img = colorize(temp, "inferno")
    assert img.shape == (HALF, WIDTH, 3) and img.dtype == np.uint8
    flat = colorize(np.full((4, 4), 25.0, np.float32))  # zero span must not crash
    assert flat.shape == (4, 4, 3)
    with pytest.raises(ValueError):
        colorize(temp, "nope")


# ---- the film's thermal palette ----

def test_predator_palette_runs_black_to_pale_core_in_hard_bands():
    from app.thermal import CUSTOM_LUTS, PREDATOR_BANDS, build_band_lut

    lut = CUSTOM_LUTS["predator"]
    assert lut.shape == (256, 1, 3) and lut.dtype == np.uint8
    colours = [tuple(int(v) for v in lut[i, 0][::-1]) for i in range(256)]  # BGR -> RGB
    assert colours[0] == (0, 0, 0), "coldest is black"
    assert colours[255] == PREDATOR_BANDS[-1][0] and min(colours[255]) > 200, "hottest is a pale core"
    runs = [colours[0]] + [c for prev, c in zip(colours, colours[1:]) if c != prev]
    assert runs == [band[0] for band in PREDATOR_BANDS], "every band appears once, in order, with hard edges"
    # the order of the hues, coldest to hottest: blues first, then green, yellow, orange, red, pink last
    blues = [c for c in runs[1:8]]
    assert all(b > r and b > g * 0.9 for r, g, b in blues), "the cold half is blue"
    assert runs[9][1] > runs[9][0] and runs[11][0] > 200 and runs[11][1] > 180  # green, then yellow
    assert runs[13][0] > 200 and runs[13][1] < 80, "red"
    # a band's width follows its weight (the bright blue band is the widest)
    widths = [colours.count(c) for c in runs]
    assert widths[4] == max(widths) and sum(widths) == 256
    # a tiny table with two bands: hard edge in the middle
    two = build_band_lut([((255, 0, 0), 1), ((0, 0, 255), 1)])
    assert tuple(two[10, 0]) == (0, 0, 255) and tuple(two[250, 0]) == (255, 0, 0)  # BGR


def test_colorize_with_the_predator_palette():
    temp = np.linspace(10, 40, HALF * WIDTH, dtype=np.float32).reshape(HALF, WIDTH)
    img = colorize(temp, "predator")
    assert img.shape == (HALF, WIDTH, 3) and img.dtype == np.uint8
    colours = {tuple(int(v) for v in px) for px in img.reshape(-1, 3)}
    assert len(colours) == 17, "only the band colours, no blending in between"
    assert tuple(img[0, 0][::-1]) == (0, 0, 0) and min(img[-1, -1]) > 200  # coldest pixel black, hottest pale
    manual = colorize(temp, "predator", vmin=0, vmax=100)  # manual range: the whole picture is in the cold half
    assert manual.reshape(-1, 3).max() < 255 and len({tuple(p) for p in manual.reshape(-1, 3)}) < 17
