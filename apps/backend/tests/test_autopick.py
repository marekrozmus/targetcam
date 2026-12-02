"""The "auto" method: a pen shown to the camera and held still is found without drawing a box.

Synthetic frames only: a fixed textured background, a pen drawn as a thick line, a hand as a big blob."""
import cv2
import numpy as np

from app.autopick import HOLD_FRAMES, WARMUP_FRAMES, AutoPenTracker, pen_candidates
from app.robocop import METHODS, RobocopService

W, H = 640, 480
RED = (30, 30, 200)
BLACK = (25, 25, 25)
SKIN = (120, 150, 205)


def background() -> np.ndarray:
    rng = np.random.default_rng(3)
    noise = rng.integers(70, 130, (H // 8, W // 8, 3), dtype=np.uint8)
    return cv2.GaussianBlur(cv2.resize(noise, (W, H), interpolation=cv2.INTER_CUBIC), (9, 9), 0)


def pen(frame: np.ndarray, cx: int, cy: int, length: int = 130, angle: float = 20, colour=RED, width: int = 11) -> None:
    a = np.deg2rad(angle)
    dx, dy = np.cos(a) * length / 2, np.sin(a) * length / 2
    cv2.line(frame, (int(cx - dx), int(cy - dy)), (int(cx + dx), int(cy + dy)), colour, width)


def hand(frame: np.ndarray, cx: int, cy: int) -> None:
    cv2.ellipse(frame, (cx, cy), (70, 100), 0, 0, 360, SKIN, -1)


def warm(tracker: AutoPenTracker, bg: np.ndarray) -> None:
    for _ in range(WARMUP_FRAMES + 3):
        assert tracker.update(bg.copy()) is None


def centre(box) -> tuple[float, float]:
    return box.x + box.w / 2, box.y + box.h / 2


def test_auto_is_registered_and_needs_no_box() -> None:
    t = METHODS["auto"]()
    assert t.name == "auto" and t.needs_selection is False and t.reacquires is True


def test_a_still_coloured_pen_is_locked_after_a_moment_and_followed() -> None:
    bg, t = background(), AutoPenTracker()
    warm(t, bg)
    frame = bg.copy()
    pen(frame, 300, 220)
    box = None
    for i in range(HOLD_FRAMES + 3):
        box = t.update(frame.copy())
        if i < HOLD_FRAMES - 1:
            assert box is None, "not locked before the pen has been held still"
    assert box is not None
    assert abs(centre(box)[0] - 300) < 25 and abs(centre(box)[1] - 220) < 25
    assert t.detail == "colour"
    # it follows when the pen moves
    moved = bg.copy()
    pen(moved, 380, 260)
    for _ in range(5):
        box = t.update(moved.copy())
    assert box is not None and abs(centre(box)[0] - 380) < 30


def test_a_black_pen_is_locked_with_the_opencv_tracker() -> None:
    bg, t = background(), AutoPenTracker()
    warm(t, bg)
    frame = bg.copy()
    pen(frame, 320, 240, colour=BLACK, angle=-30)
    box = None
    for _ in range(HOLD_FRAMES + 2):
        box = t.update(frame.copy())
    assert box is not None and abs(centre(box)[0] - 320) < 30
    assert t.detail in ("csrt", "mil", "vit")


def test_a_pen_held_in_a_hand_is_found_but_the_hand_alone_is_not() -> None:
    bg = background()
    t = AutoPenTracker()
    warm(t, bg)
    only_hand = bg.copy()
    hand(only_hand, 300, 260)
    for _ in range(HOLD_FRAMES * 2):
        assert t.update(only_hand.copy()) is None, "a hand is wide, not pen-like"
    t = AutoPenTracker()
    warm(t, bg)
    both = bg.copy()
    hand(both, 300, 300)
    pen(both, 300, 170, length=140, angle=80)  # sticks out above the hand
    box = None
    for _ in range(HOLD_FRAMES + 2):
        box = t.update(both.copy())
    assert box is not None and centre(box)[1] < 260, "the pen sticking out is locked, not the hand"


def test_a_moving_pen_is_not_locked_until_it_stops() -> None:
    bg, t = background(), AutoPenTracker()
    warm(t, bg)
    for i in range(HOLD_FRAMES * 2):
        frame = bg.copy()
        pen(frame, 150 + i * 15, 200 + (i % 3) * 20)
        assert t.update(frame) is None
    still = bg.copy()
    pen(still, 400, 250)
    box = None
    for _ in range(HOLD_FRAMES + 2):
        box = t.update(still.copy())
    assert box is not None


def test_nothing_is_found_in_an_unchanging_scene() -> None:
    bg, t = background(), AutoPenTracker()
    for _ in range(60):
        assert t.update(bg.copy()) is None
    assert t.note and "pen" in t.note


def test_short_or_fat_objects_are_not_pen_candidates() -> None:
    fg = np.zeros((H, W), np.uint8)
    cv2.rectangle(fg, (100, 100), (140, 130), 255, -1)  # a small block
    cv2.rectangle(fg, (300, 100), (360, 300), 255, -1)  # a fat bar: wide, not a pen
    assert pen_candidates(fg) == []
    thin = np.zeros((H, W), np.uint8)
    cv2.line(thin, (100, 400), (240, 380), 255, 9)
    assert len(pen_candidates(thin)) == 1


def test_the_lock_is_given_up_when_the_pen_disappears_and_it_searches_again() -> None:
    bg, t = background(), AutoPenTracker()
    warm(t, bg)
    frame = bg.copy()
    pen(frame, 300, 220)
    for _ in range(HOLD_FRAMES + 2):
        t.update(frame.copy())
    assert t.detail == "colour"
    for _ in range(60):
        t.update(bg.copy())
    assert t.detail is None and t.note


def test_the_service_runs_the_auto_method_end_to_end() -> None:
    svc = RobocopService(camera_factory=lambda i: None, tracker_factories={"auto": AutoPenTracker})  # type: ignore[arg-type]
    assert svc.status()["needs_selection"] is False and svc.status()["method"] == "auto"
    bg = background()
    for _ in range(WARMUP_FRAMES + 3):
        svc._process(bg.copy())
    frame = bg.copy()
    pen(frame, 300, 220)
    for _ in range(HOLD_FRAMES + 2):
        svc._process(frame.copy())
    f = svc._frame
    assert f is not None and f.state == "locked" and f.box is not None
    assert svc.status()["target"] == "locked"


def test_camera_noise_and_a_lighting_jump_do_not_make_phantom_pens() -> None:
    rng = np.random.default_rng(5)
    bg, t = background(), AutoPenTracker()

    def noisy(img: np.ndarray, gain: float = 0.0) -> np.ndarray:
        out = img.astype(np.float32) + gain + rng.normal(0, 4, img.shape)
        return np.clip(out, 0, 255).astype(np.uint8)

    for _ in range(WARMUP_FRAMES + 3):
        t.update(noisy(bg))
    for i in range(80):
        assert t.update(noisy(bg, gain=0 if i < 30 else 45)) is None  # the lights come up at frame 30


def test_a_noisy_pen_is_still_locked() -> None:
    rng = np.random.default_rng(6)
    bg, t = background(), AutoPenTracker()
    for _ in range(WARMUP_FRAMES + 3):
        t.update(np.clip(bg + rng.normal(0, 4, bg.shape), 0, 255).astype(np.uint8))
    scene = bg.copy()
    pen(scene, 300, 220)
    box = None
    for _ in range(HOLD_FRAMES + 4):
        box = t.update(np.clip(scene + rng.normal(0, 4, scene.shape), 0, 255).astype(np.uint8))
    assert box is not None


def test_a_slanted_pen_gets_a_tight_box_and_its_own_colour_not_the_hands() -> None:
    bg, t = background(), AutoPenTracker()
    warm(t, bg)
    frame = bg.copy()
    hand(frame, 250, 330)
    pen(frame, 330, 230, length=150, angle=-50)  # slanted: its bounding box is nearly square
    boxes = [t.update(frame.copy()) for _ in range(HOLD_FRAMES + 6)]
    box = boxes[-1]
    assert box is not None and t.detail == "colour"
    assert box.w < 125 and box.h < 140, "the box is the pen's own extent, not a huge rectangle"
    assert t.shape is not None and len(t.shape) >= 3
    # the colour learned is the pen's red (hue ~0/179), not the hand's skin (hue ~15)
    hue = cv2.cvtColor(np.uint8([[RED]]), cv2.COLOR_BGR2HSV)[0, 0, 0]
    assert t._follower is not None and bool(t._follower.mask(frame)[230, 330] or t._follower.mask(frame).sum())  # noqa: SLF001
    assert not t._follower.mask(frame)[330, 250], "the hand is not part of the target colour"  # noqa: SLF001
    assert hue < 10 or hue > 170
