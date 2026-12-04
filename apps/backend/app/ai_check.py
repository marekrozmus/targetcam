"""Check the AI detector on its own, without the web app (isolates install/model problems).

  python -m app.ai_check                      # one frame from camera 0 (DirectShow on Windows)
  python -m app.ai_check --image photo.jpg --prompt "face, cup, phone"
  python -m app.ai_check --camera 1

Prints timings and detections and saves an annotated picture to ../../output/ai_check.png.
The first run downloads the model, which can take a while.
"""
import argparse
import time
from pathlib import Path

import cv2

from .ai import parse_prompt
from .detectors import RoutingDetector
from .robocop import VisibleCamera

SAMPLES = Path(__file__).resolve().parents[3] / "output"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--prompt", default="face, cup")
    args = ap.parse_args()

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            print(f"cannot read {args.image}")
            return 1
    else:
        with VisibleCamera(args.camera) as cam:
            frame = cam.read()
    print(f"frame {frame.shape[1]}x{frame.shape[0]}")

    classes = parse_prompt(args.prompt)
    det = RoutingDetector()
    t0 = time.time()
    try:
        det.detect(frame, classes)  # first call loads the model (and downloads it once)
    except Exception as exc:
        print(f"FAILED to load/run the detector: {type(exc).__name__}: {exc}")
        return 2
    print(f"model loaded + first detection: {time.time() - t0:.1f} s")
    t1 = time.time()
    runs = 5
    for _ in range(runs):
        found = det.detect(frame, classes)
    print(f"steady speed: {(time.time() - t1) / runs * 1000:.0f} ms per detection")
    print(f"looking for {classes}: {len(found)} detection(s)")
    if getattr(det, "warning", None):
        print(f"  NOTE: {det.warning}")
    for d in sorted(found, key=lambda d: -d.score):
        print(f"  {d.label} {d.score:.2f} at x={d.x:.0f} y={d.y:.0f} w={d.w:.0f} h={d.h:.0f}")
        cv2.rectangle(frame, (int(d.x), int(d.y)), (int(d.x + d.w), int(d.y + d.h)), (0, 255, 0), 2)
        cv2.putText(frame, f"{d.label} {d.score:.2f}", (int(d.x), max(12, int(d.y) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    SAMPLES.mkdir(exist_ok=True)
    cv2.imwrite(str(SAMPLES / "ai_check.png"), frame)
    print(f"saved {SAMPLES / 'ai_check.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
