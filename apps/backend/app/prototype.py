"""Phase 1 prototype.

  uv run python -m app.prototype            # grab one frame, print stats, save to ../../output
  uv run python -m app.prototype --live     # live preview window (q to quit)
  uv run python -m app.prototype --colormap turbo --scale 4
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from .camera import P2Camera
from .thermal import COLORMAP_NAMES, colorize, compute_stats, raw_to_celsius, split_frame

SAMPLES = Path(__file__).resolve().parents[3] / "output"


def annotate(img: np.ndarray, stats, scale: int) -> np.ndarray:
    big = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    for (x, y), label, color in (
        (stats.max_xy, f"{stats.max_c:.1f}C", (255, 255, 255)),
        (stats.min_xy, f"{stats.min_c:.1f}C", (255, 200, 0)),
    ):
        p = (x * scale + scale // 2, y * scale + scale // 2)
        cv2.drawMarker(big, p, color, cv2.MARKER_CROSS, 12, 1)
        cv2.putText(big, label, (p[0] + 8, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    h, w = big.shape[:2]
    cv2.drawMarker(big, (w // 2, h // 2), (0, 255, 0), cv2.MARKER_CROSS, 10, 1)
    cv2.putText(big, f"center {stats.center_c:.1f}C", (6, h - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    return big


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--index", type=int, default=None, help="camera index (default: auto-detect)")
    ap.add_argument("--colormap", default="predator", choices=list(COLORMAP_NAMES))
    ap.add_argument("--scale", type=int, default=3)
    args = ap.parse_args()

    with P2Camera(args.index) as cam:
        print(f"P2 Pro opened at index {cam.index}")
        while True:
            frame = cam.read()
            gray, raw = split_frame(frame)
            temp = raw_to_celsius(raw)
            stats = compute_stats(temp)
            print(f"min {stats.min_c:.1f}  max {stats.max_c:.1f}  center {stats.center_c:.1f} C")
            view = annotate(colorize(temp, args.colormap), stats, args.scale)
            if not args.live:
                SAMPLES.mkdir(exist_ok=True)
                frame.tofile(SAMPLES / "frame.raw")
                np.save(SAMPLES / "temp_c.npy", temp)
                cv2.imwrite(str(SAMPLES / "thermal.png"), view)
                cv2.imwrite(str(SAMPLES / "gray.png"), gray)
                print(f"saved to {SAMPLES}")
                return 0
            cv2.imshow("targetcam", view)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                return 0


if __name__ == "__main__":
    raise SystemExit(main())
