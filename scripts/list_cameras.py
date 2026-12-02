"""Diagnose camera scanning: for every index and backend, show how long open/read take.

  .\\.venv\\Scripts\\python.exe scripts\\list_cameras.py    (any Python with opencv-python will do)

Each probe runs in a thread with a 6 s timeout, so a hanging camera shows up as HANG
instead of freezing this script. Stop the Targetcam backend first if you want to see
the thermal camera too (it keeps that camera open).
"""
import sys
import threading
import time

import cv2

BACKENDS = [("MSMF", cv2.CAP_MSMF), ("DSHOW", cv2.CAP_DSHOW)] if sys.platform == "win32" else [("ANY", cv2.CAP_ANY)]
MAX_INDEX = 8
TIMEOUT = 6.0


def probe(backend: int, index: int, out: dict) -> None:
    t0 = time.time()
    cap = cv2.VideoCapture(index, backend)
    out["open_s"] = time.time() - t0
    out["opened"] = cap.isOpened()
    if out["opened"]:
        t1 = time.time()
        ok, frame = False, None
        for _ in range(10):
            ok, frame = cap.read()
            if ok and frame is not None:
                break
        out["read_s"] = time.time() - t1
        out["shape"] = None if not ok else tuple(frame.shape)
    cap.release()


def main() -> None:
    print(f"OpenCV {cv2.__version__}")
    for name, backend in BACKENDS:
        print(f"\n== {name} ==")
        for index in range(MAX_INDEX):
            out: dict = {}
            t = threading.Thread(target=probe, args=(backend, index, out), daemon=True)
            t0 = time.time()
            t.start()
            t.join(TIMEOUT)
            if t.is_alive():
                print(f"  #{index}: HANG (no result after {TIMEOUT:.0f} s)")
            elif not out.get("opened"):
                print(f"  #{index}: not available (open took {out['open_s']:.2f} s)")
            else:
                print(f"  #{index}: OK shape={out['shape']} open {out['open_s']:.2f} s, read {out['read_s']:.2f} s")
            if time.time() - t0 > TIMEOUT:
                print("     (this index is slow; the app's scan will skip it after its own timeout)")


if __name__ == "__main__":
    main()
