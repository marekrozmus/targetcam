"""Open the InfiRay P2 Pro and grab raw frames.

Findings from Phase 0: use the MSMF backend with CAP_PROP_CONVERT_RGB=0 (it
returns the raw 256x384 YUY2 frame; DSHOW converts to BGR and loses the
temperature half). Camera indices vary (laptop webcam, other USB cameras), so
the camera is identified by frame size, not by a fixed index. No vendor
command was needed: the default stream already contains the temperature rows.
"""
import sys
import time

import cv2
import numpy as np

from .thermal import FRAME_BYTES, HEIGHT, WIDTH

# The raw (unconverted) frame is needed, so the capture API matters: Media Foundation on Windows, V4L2 on Linux.
# macOS (AVFoundation) always converts to BGR, so the temperature rows are lost there and the P2 Pro is not
# recognised on a Mac: Predator mode needs Windows or Linux. Robocop and Terminator (normal webcams) work everywhere.
BACKEND = {"win32": cv2.CAP_MSMF, "darwin": cv2.CAP_AVFOUNDATION}.get(sys.platform, cv2.CAP_V4L2)
MAX_INDEX = 6  # camera indices are contiguous; a few are plenty (each failed open logs a warning)
WARMUP_READS = 10  # first frames can be empty
READ_ATTEMPTS = 100  # while streaming: a short stall (about 1 s) is waited out instead of reconnecting
READ_DELAY = 0.01


def _open(index: int, backend: int = BACKEND) -> cv2.VideoCapture | None:
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUY2"))
    cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)  # keep raw YUY2
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    return cap


def _read(cap: cv2.VideoCapture, attempts: int = WARMUP_READS, delay: float = 0.0) -> np.ndarray | None:
    for _ in range(attempts):
        ok, frame = cap.read()
        if ok and frame is not None:
            return frame
        if delay:
            time.sleep(delay)
    return None


def is_p2_frame(frame: np.ndarray | None) -> bool:
    return frame is not None and frame.dtype == np.uint8 and frame.nbytes == FRAME_BYTES


def find_p2_pro(max_index: int = MAX_INDEX) -> int | None:
    """Return the camera index whose raw frame is 256x384 YUY2, or None."""
    for index in range(max_index):
        cap = _open(index)
        if cap is None:
            continue
        try:
            if is_p2_frame(_read(cap)):
                return index
        finally:
            cap.release()
    return None


class P2Camera:
    """Context manager around the P2 Pro capture."""

    def __init__(self, index: int | None = None):
        self.index = index
        self._cap: cv2.VideoCapture | None = None

    def open(self) -> "P2Camera":
        if self.index is None:
            self.index = find_p2_pro()
            if self.index is None:
                raise RuntimeError("P2 Pro not found (no camera returned a 256x384 YUY2 frame)")
        self._cap = _open(self.index)
        if self._cap is None:
            raise RuntimeError(f"cannot open camera index {self.index}")
        return self

    def read(self) -> np.ndarray:
        """Return one raw frame; raises if the camera stops delivering."""
        if self._cap is None:
            raise RuntimeError("camera is not open")
        frame = _read(self._cap, READ_ATTEMPTS, READ_DELAY)
        if not is_p2_frame(frame):
            raise RuntimeError("camera returned no valid P2 Pro frame")
        return frame

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "P2Camera":
        return self.open()

    def __exit__(self, *exc) -> None:
        self.close()
