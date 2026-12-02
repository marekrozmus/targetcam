"""Background capture service: grabs frames, decodes, renders, keeps the latest.

One capture thread feeds every client. Clients read `latest()` and simply skip
frames they are too slow for, so a slow browser never slows the camera down.
"""
import threading
import time
from dataclasses import dataclass
from typing import Callable, Literal

import cv2
import numpy as np
from pydantic import BaseModel, model_validator

from .camera import P2Camera
from .thermal import COLORMAP_NAMES, Stats, colorize, compute_stats, raw_to_celsius, split_frame

RECONNECT_DELAY = 2.0
IDLE_STOP_SECONDS = 5.0  # camera is released this long after the last stream client left
JPEG_QUALITY = 85


class Config(BaseModel):
    colormap: Literal[COLORMAP_NAMES] = "predator"  # type: ignore[valid-type]  # the film's thermal palette
    range_mode: Literal["auto", "manual"] = "auto"
    vmin: float | None = None
    vmax: float | None = None
    offset: float = 0.0  # added to every temperature (emissivity/calibration)
    mirror: bool = False
    rotate: Literal[0, 90, 180, 270] = 0

    @model_validator(mode="after")
    def _check_range(self):
        if self.range_mode == "manual":
            if self.vmin is None or self.vmax is None or self.vmin >= self.vmax:
                raise ValueError("manual range needs vmin < vmax")
        return self


@dataclass(frozen=True)
class Frame:
    seq: int
    ts: float
    temp: np.ndarray  # float32 deg C, after offset/mirror/rotate
    raw: np.ndarray  # uint16 raw values, after mirror/rotate
    jpeg: bytes
    stats: Stats
    vmin: float
    vmax: float


def transform(arr: np.ndarray, cfg: Config) -> np.ndarray:
    out = arr[:, ::-1] if cfg.mirror else arr
    if cfg.rotate:
        out = np.rot90(out, k=cfg.rotate // 90 * -1)  # clockwise
    return np.ascontiguousarray(out)


class CaptureService:
    def __init__(
        self,
        camera_factory: Callable[[], P2Camera] = P2Camera,
        idle_stop_seconds: float = IDLE_STOP_SECONDS,
    ):
        self._factory = camera_factory
        self._idle_stop = idle_stop_seconds
        self._life = threading.Lock()  # serialises start/stop decisions
        self._clients = 0
        self._idle_timer: threading.Timer | None = None
        self._known_index: int | None = None  # reused on reconnect so we do not re-scan every camera
        self._cfg = Config()
        self._lock = threading.Lock()
        self._frame: Frame | None = None
        self._seq = 0
        self._state = "stopped"  # stopped | connecting | streaming | disconnected
        self._error: str | None = None
        self._camera_index: int | None = None
        self._fps = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # -- lifecycle --
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="capture", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        self._state = "stopped"

    # -- on demand: the camera is only open while someone watches the thermal stream --
    def client_connected(self) -> None:
        with self._life:
            self._clients += 1
            if not (self._thread and self._thread.is_alive()):
                print("[targetcam] thermal camera: viewer connected, opening", flush=True)
            if self._idle_timer is not None:
                self._idle_timer.cancel()
                self._idle_timer = None
            self.start()

    def client_disconnected(self) -> None:
        with self._life:
            self._clients = max(0, self._clients - 1)
            if self._clients == 0:
                self._idle_timer = threading.Timer(self._idle_stop, self._stop_if_idle)
                self._idle_timer.daemon = True
                self._idle_timer.start()

    def _stop_if_idle(self) -> None:
        with self._life:
            if self._clients == 0:
                print("[targetcam] thermal camera: no viewer left, releasing", flush=True)
                self.stop()  # releases the camera

    # -- access --
    def latest(self) -> Frame | None:
        with self._lock:
            return self._frame

    def get_config(self) -> Config:
        with self._lock:
            return self._cfg

    def set_config(self, cfg: Config) -> None:
        with self._lock:
            self._cfg = cfg

    def status(self) -> dict:
        with self._lock:
            f = self._frame
            return {
                "state": self._state,
                "error": self._error,
                "camera_index": self._camera_index,
                "fps": round(self._fps, 1),
                "width": int(f.temp.shape[1]) if f else None,
                "height": int(f.temp.shape[0]) if f else None,
                "frames": self._seq,
            }

    # -- internals --
    def _set_state(self, state: str, error: str | None = None) -> None:
        with self._lock:
            self._state, self._error = state, error

    def _run(self) -> None:
        while not self._stop.is_set():
            self._set_state("connecting")
            streaming = False
            try:
                cam = self._factory()
                if getattr(cam, "index", 0) is None and self._known_index is not None:
                    cam.index = self._known_index  # after a hiccup: same camera, no full scan
                with cam:
                    with self._lock:
                        self._camera_index = self._known_index = cam.index
                    self._set_state("streaming")
                    streaming = True
                    self._loop(cam)
            except Exception as exc:  # camera missing/unplugged: retry
                if not streaming:
                    self._known_index = None  # could not even open it: scan again next time
                self._set_state("disconnected", str(exc))
                self._stop.wait(RECONNECT_DELAY)

    def _loop(self, cam: P2Camera) -> None:
        last = time.monotonic()
        while not self._stop.is_set():
            raw_frame = cam.read()
            self._process(raw_frame)
            now = time.monotonic()
            inst = 1.0 / max(now - last, 1e-6)
            last = now
            self._fps = inst if self._fps == 0 else 0.9 * self._fps + 0.1 * inst

    def _process(self, raw_frame: np.ndarray) -> None:
        cfg = self.get_config()
        _, raw = split_frame(raw_frame)
        raw = transform(raw, cfg)
        temp = raw_to_celsius(raw, cfg.offset)
        stats = compute_stats(temp)
        if cfg.range_mode == "manual":
            vmin, vmax = cfg.vmin, cfg.vmax
        else:
            vmin, vmax = stats.min_c, stats.max_c
        img = colorize(temp, cfg.colormap, vmin, vmax)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok:
            return
        with self._lock:
            self._seq += 1
            self._frame = Frame(self._seq, time.time(), temp, raw, buf.tobytes(), stats, vmin, vmax)
