"""Phase 0 test: scan all cameras on Windows, find the P2 Pro and save a frame.

Run from the venv:  .\\.venv\\Scripts\\python capture_test.py
For every backend/index it prints what the camera reports and saves
frame_<backend>_<index>.png so you can see which one is the P2 Pro.
A raw YUY2 256x384 frame also saves frame_raw.bin plus top/bottom PNGs.
"""
import sys

import cv2
import numpy as np

W, H = 256, 384  # top 192 rows: image, bottom 192 rows: temperature data

BACKENDS = [("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF)]


def open_cam(backend, index):
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUY2"))
    cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)  # keep raw YUY2, do not convert
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    return cap


def main():
    found = False
    for name, backend in BACKENDS:
        for index in range(6):
            cap = open_cam(backend, index)
            if cap is None:
                continue
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"[{name} #{index}] opened, reports {w}x{h}")
            ok, frame = False, None
            for _ in range(10):  # first frames can be empty
                ok, frame = cap.read()
                if ok:
                    break
            cap.release()
            if not ok:
                print("   read() failed")
                continue
            print(f"   frame shape={frame.shape} dtype={frame.dtype} bytes={frame.nbytes}")
            tag = f"{name}_{index}"
            if frame.ndim == 3 and frame.shape[2] == 3:
                cv2.imwrite(f"frame_{tag}.png", frame)
                print(f"   saved frame_{tag}.png")
            if frame.nbytes == W * H * 2:  # raw YUY2 from the P2 Pro
                found = True
                frame.tofile("frame_raw.bin")
                yuy2 = frame.reshape(H, W, 2)
                bgr = cv2.cvtColor(yuy2, cv2.COLOR_YUV2BGR_YUY2)
                cv2.imwrite("frame_top.png", bgr[: H // 2])
                cv2.imwrite("frame_bottom.png", bgr[H // 2 :])
                raw16 = yuy2[H // 2 :].reshape(-1).view("<u2").reshape(H // 2, W)
                print(f"   *** RAW P2 PRO FRAME *** bottom half uint16: "
                      f"min={raw16.min()} max={raw16.max()} center={raw16[H // 4, W // 2]}")
                print("   saved frame_raw.bin, frame_top.png, frame_bottom.png")
    if not found:
        print("No raw 256x384 YUY2 frame found (see the per-camera lines above)")
    return 0 if found else 1


if __name__ == "__main__":
    sys.exit(main())
