"""FastAPI app: status, config, temperature access, snapshots and the live stream.

Run:  python -m uvicorn app.main:app --port 8000
"""
import asyncio
import csv
import faulthandler
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Query, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .capture import CaptureService, Config, Frame
from .models import ModelNeeded, models
from .robocop import NoPictureError, RobocopFrame, RobocopService, list_cameras
from .thermal import colorize

WEB_DIR = Path(__file__).resolve().parents[2] / "web" / "out"  # the built web app (`python run.py` makes it)
SNAPSHOT_DIR = Path(__file__).resolve().parents[3] / "output" / "snapshots"
faulthandler.enable()  # a native crash (camera driver) prints a traceback instead of vanishing

# Webcams usually face the user: show the image like a mirror (moving left moves the picture left).
# The service itself defaults to off; only the app turns it on, and the browser's saved choice wins.
ROBOCOP_MIRROR_DEFAULT = True
STREAM_POLL = 0.01  # seconds between checks for a new frame


async def pump(ws: WebSocket, get_frame, make_meta) -> None:
    """Send every new frame (JSON text, then the JPEG) until the client leaves.

    The client never sends anything, so a pending receive() completes exactly when it disconnects.
    That is what ends the loop when no frames are flowing (e.g. a stalled camera): sending alone
    would never fail then, and the handler would live on, keeping the camera in use."""
    gone = asyncio.create_task(ws.receive())
    gone.add_done_callback(lambda t: t.cancelled() or t.exception())  # no "never retrieved" noise
    last_seq = 0
    try:
        while not gone.done():
            f = get_frame()
            if f is None or f.seq == last_seq:
                await asyncio.sleep(STREAM_POLL)
                continue
            last_seq = f.seq  # slow clients skip frames
            await ws.send_text(json.dumps(make_meta(f)))
            await ws.send_bytes(f.jpeg)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        gone.cancel()


class CameraChoice(BaseModel):
    index: int = Field(ge=0, le=20)


class TargetBox(BaseModel):
    """Normalized (0..1) box relative to the displayed image."""
    x: float = Field(ge=0, lt=1)
    y: float = Field(ge=0, lt=1)
    w: float = Field(gt=0, le=1)
    h: float = Field(gt=0, le=1)


class MethodChoice(BaseModel):
    method: str


class PromptChoice(BaseModel):
    prompt: str = Field(min_length=1, max_length=100)


class AiSettings(BaseModel):
    min_score: float | None = Field(default=None, ge=0.01, le=0.9)


class EmotionChoice(BaseModel):
    enabled: bool | None = None
    sensitivity: float | None = Field(default=None, ge=1.0, le=8.0)


class ScanRequest(BaseModel):
    words: str = Field(default="face", min_length=1, max_length=100)
    min_score: float | None = Field(default=None, ge=0.01, le=0.95)


class MirrorChoice(BaseModel):
    mirror: bool


def create_app(
    service: CaptureService | None = None,
    robocop: RobocopService | None = None,
    thermal_on_demand: bool = False,
    web_dir: Path | None = WEB_DIR,
) -> FastAPI:
    """`thermal_on_demand`: open the thermal camera only while a /ws/stream client is connected
    (and release it a few seconds after the last one leaves). Off by default so tests and
    scripts get a camera that is always running."""
    svc = service or CaptureService()
    robo = robocop or RobocopService(mirror=ROBOCOP_MIRROR_DEFAULT)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not thermal_on_demand:
            svc.start()
        yield
        robo.stop()
        svc.stop()

    app = FastAPI(title="Targetcam", lifespan=lifespan)
    app.state.service = svc
    app.state.robocop = robo
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Width", "X-Height", "X-Seq"],
    )

    def need_frame() -> Frame:
        frame = svc.latest()
        if frame is None:
            raise HTTPException(503, "no frame available yet")
        return frame

    def meta(f: Frame) -> dict:
        s = f.stats
        return {
            "seq": f.seq,
            "ts": f.ts,
            "width": int(f.temp.shape[1]),
            "height": int(f.temp.shape[0]),
            "min": s.min_c,
            "max": s.max_c,
            "center": s.center_c,
            "min_xy": s.min_xy,
            "max_xy": s.max_xy,
            "vmin": f.vmin,
            "vmax": f.vmax,
            "fps": svc.status()["fps"],
        }

    @app.get("/api/status")
    def status():
        return svc.status()

    @app.get("/api/config")
    def get_config():
        return svc.get_config()

    @app.post("/api/config")
    def set_config(cfg: Config):
        svc.set_config(cfg)
        return cfg

    @app.get("/api/temp")
    def temp_at(x: int = Query(ge=0), y: int = Query(ge=0)):
        f = need_frame()
        h, w = f.temp.shape
        if x >= w or y >= h:
            raise HTTPException(422, f"x,y outside the {w}x{h} frame")
        return {"x": x, "y": y, "celsius": float(f.temp[y, x]), "seq": f.seq}

    @app.get("/api/temps")
    def temps():
        """Full per-pixel temperatures as float32 little-endian, row-major."""
        f = need_frame()
        return Response(
            f.temp.astype("<f4").tobytes(),
            media_type="application/octet-stream",
            headers={
                "X-Width": str(f.temp.shape[1]),
                "X-Height": str(f.temp.shape[0]),
                "X-Seq": str(f.seq),
            },
        )

    @app.get("/api/frame.jpg")
    def frame_jpg():
        return Response(need_frame().jpeg, media_type="image/jpeg")

    @app.post("/api/snapshot")
    def snapshot():
        f = need_frame()
        SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
        stem = time.strftime("%Y%m%d-%H%M%S")
        cfg = svc.get_config()
        img = colorize(f.temp, cfg.colormap, f.vmin, f.vmax)
        png = SNAPSHOT_DIR / f"{stem}.png"
        csv_path = SNAPSHOT_DIR / f"{stem}.csv"
        cv2.imwrite(str(png), img)
        with csv_path.open("w", newline="") as fh:
            csv.writer(fh).writerows(np.round(f.temp, 2).tolist())
        return {"png": str(png), "csv": str(csv_path), "seq": f.seq}

    @app.websocket("/ws/stream")
    async def stream(ws: WebSocket):
        """Per new frame: a JSON text message, then the JPEG as a binary message."""
        await ws.accept()
        if thermal_on_demand:
            svc.client_connected()
        try:
            await pump(ws, svc.latest, meta)
        finally:
            if thermal_on_demand:
                svc.client_disconnected()

    # ---- Robocop mode (visible-light camera + one locked target) ----

    def robo_meta(f: RobocopFrame) -> dict:
        target = None
        if f.box is not None:
            cx, cy = f.box.x + f.box.w / 2, f.box.y + f.box.h / 2
            target = {
                "x": f.box.x, "y": f.box.y, "w": f.box.w, "h": f.box.h,
                "cx": cx, "cy": cy,
                # offset of the target centre from the image centre, -1..1 (for pan/tilt later)
                "dx": (cx - f.width / 2) / (f.width / 2),
                "dy": (cy - f.height / 2) / (f.height / 2),
                # outline polygon [[x, y], ...] in image pixels, or null (then draw the box)
                "shape": [list(pt) for pt in f.shape] if f.shape else None,
                # expression of a face target, only while emotion reading is on: {label, score, scores}
                "emotion": f.emotion,
            }
        return {"seq": f.seq, "ts": f.ts, "width": f.width, "height": f.height,
                "state": f.state, "target": target, "fps": robo.status()["fps"]}

    @app.get("/api/robocop/cameras")
    def robocop_cameras():
        """Working visible-light cameras. Probes each index (can take a few seconds)."""
        st = robo.status()
        thermal_index = svc.status()["camera_index"]
        open_index = st["camera_index"] if st["state"] == "streaming" else None
        exclude = {thermal_index} if thermal_index is not None else set()
        cams = list_cameras(exclude=exclude, skip={open_index} if open_index is not None else set())
        if open_index is not None:  # already open here, cannot be probed a second time
            cams.append({"index": open_index, "width": st["width"], "height": st["height"]})
        return sorted(cams, key=lambda c: c["index"])

    @app.post("/api/robocop/camera")
    def robocop_camera(choice: CameraChoice):
        if choice.index == svc.status()["camera_index"]:
            raise HTTPException(409, "that camera is the thermal camera")
        robo.start_camera(choice.index)
        return robo.status()

    @app.post("/api/robocop/stop")
    def robocop_stop():
        robo.stop()
        return robo.status()

    @app.get("/api/robocop/status")
    def robocop_status():
        return robo.status()

    @app.post("/api/robocop/method")
    def robocop_method(choice: MethodChoice):
        try:
            robo.set_method(choice.method)
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        return robo.status()

    @app.post("/api/robocop/prompt")
    def robocop_prompt(choice: PromptChoice):
        """What the AI method looks for ("pen", or comma separated: "pen, scissors")."""
        try:
            robo.set_prompt(choice.prompt)
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        return robo.status()

    @app.post("/api/robocop/ai")
    def robocop_ai(settings: AiSettings):
        """Cut-off score of the AI method (lower finds more, with more false hits)."""
        try:
            robo.configure_ai(settings.min_score)
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        return robo.status()

    @app.get("/api/models")
    def models_list():
        """The models the features can use and whether each is on disk, waiting for the user's OK, or declined."""
        return models.listing()

    @app.post("/api/models/{key}/download")
    def models_download(key: str):
        """The user agrees to download a model: it is fetched once in the background."""
        try:
            models.allow(key)
        except KeyError as exc:
            raise HTTPException(404, str(exc))
        return models.listing()

    @app.post("/api/models/{key}/decline")
    def models_decline(key: str):
        try:
            models.decline(key)
        except KeyError as exc:
            raise HTTPException(404, str(exc))
        return models.listing()

    @app.post("/api/robocop/scan")
    def robocop_scan(req: ScanRequest):
        """Terminator mode: look for the words once in the current picture and return what was found."""
        try:
            if req.min_score is None:
                return robo.scan(req.words)
            return robo.scan(req.words, req.min_score)
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        except NoPictureError as exc:
            raise HTTPException(409, str(exc))
        except ModelNeeded as exc:  # the user has not agreed to the download (yet)
            raise HTTPException(409, str(exc))
        except (ImportError, RuntimeError) as exc:  # a model could not be downloaded or loaded
            raise HTTPException(503, str(exc))

    @app.post("/api/robocop/emotion")
    def robocop_emotion(choice: EmotionChoice):
        """Read the expression of a face target (switches to the AI method looking for "face")."""
        try:
            robo.configure_emotion(choice.sensitivity)
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        if choice.enabled is not None:
            robo.enable_emotion(choice.enabled)
        return robo.status()

    @app.post("/api/robocop/emotion/calibrate")
    def robocop_emotion_calibrate():
        """Learn the resting face: keep a neutral expression for about 1.5 s."""
        robo.calibrate_emotion()
        return robo.status()

    @app.delete("/api/robocop/emotion/calibrate")
    def robocop_emotion_calibrate_clear():
        robo.clear_emotion_calibration()
        return robo.status()

    @app.post("/api/robocop/mirror")
    def robocop_mirror(choice: MirrorChoice):
        robo.set_mirror(choice.mirror)
        return robo.status()

    @app.post("/api/robocop/target")
    def robocop_target(box: TargetBox):
        if not robo.status()["needs_selection"]:
            raise HTTPException(409, "this method finds the target by itself, no box needed")
        try:
            robo.select_target(box.x, box.y, box.w, box.h)
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        return {"ok": True}

    @app.delete("/api/robocop/target")
    def robocop_untarget():
        robo.clear_target()
        return {"ok": True}

    @app.get("/api/robocop/frame.jpg")
    def robocop_frame():
        f = robo.latest()
        if f is None:
            raise HTTPException(503, "no frame available yet")
        return Response(f.jpeg, media_type="image/jpeg")

    @app.websocket("/ws/robocop")
    async def robocop_stream(ws: WebSocket):
        """Same protocol as /ws/stream: JSON text, then the JPEG as binary."""
        await ws.accept()
        await pump(ws, robo.latest, robo_meta)

    if web_dir is not None and (web_dir / "index.html").is_file():
        # registered last, so every /api and /ws route above wins; this serves the page itself
        app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")

    return app


app = create_app(thermal_on_demand=True)
