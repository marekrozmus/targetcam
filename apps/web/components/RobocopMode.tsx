"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { API_URL, ROBOCOP_WS_URL } from "@/lib/api";
import ModelConsent from "./ModelConsent";
import RobocopControls from "./RobocopControls";
import RobocopOverlay, { type Drag } from "./RobocopOverlay";
import RobocopStatusBar from "./RobocopStatusBar";
import ViewHud from "./ViewHud";
import { Interlacer } from "@/lib/interlace";
import { useAim } from "@/lib/useAim";
import { useFrameStream } from "@/lib/useFrameStream";
import { type CameraInfo, type RobocopMeta, type RobocopStatus } from "@/lib/types";

const MIN_DRAG = 0.01; // ignore accidental clicks
const MIRROR_KEY = "targetcam.robocop.mirror";
const FILM_KEY = "targetcam.robocop.film";
const VERDICT_KEY = "targetcam.robocop.verdict";

const clamp01 = (v: number) => Math.min(1, Math.max(0, v));

async function send(path: string, method: "POST" | "DELETE", body?: unknown): Promise<Response> {
  return fetch(`${API_URL}${path}`, {
    method,
    headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
}

/** Robocop mode: pick a normal camera, drag a box around the pen, a tracker follows only that. */
export default function RobocopMode() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const viewRef = useRef<HTMLDivElement>(null);
  const [cameras, setCameras] = useState<CameraInfo[] | null>(null);
  const [scanning, setScanning] = useState(false);
  const [status, setStatus] = useState<RobocopStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [drag, setDrag] = useState<Drag | null>(null);

  // "Film look": scanlines, interlacing, muted colours, vignette (see the reference image).
  const [film, setFilm] = useState(true);
  const [verdict, setVerdict] = useState(true); // joke "HR verdict" under the expression
  const [showRaw, setShowRaw] = useState(false); // also show what the emotion model itself says
  useEffect(() => {
    setVerdict(localStorage.getItem(VERDICT_KEY) !== "0");
  }, []);
  const filmRef = useRef(true);
  const interlacer = useMemo(() => new Interlacer(), []);
  useEffect(() => {
    filmRef.current = film;
  }, [film]);
  useEffect(() => {
    setFilm(localStorage.getItem(FILM_KEY) !== "0");
  }, []);

  const onFrame = useCallback(
    (bmp: ImageBitmap) => {
      const canvas = canvasRef.current;
      if (canvas) interlacer.draw(canvas, bmp, filmRef.current);
      bmp.close();
    },
    [interlacer],
  );
  const { conn, meta } = useFrameStream<RobocopMeta>(ROBOCOP_WS_URL, onFrame);

  const scan = useCallback(async () => {
    setScanning(true);
    try {
      const r = await fetch(`${API_URL}/api/robocop/cameras`, {
        cache: "no-store",
        signal: AbortSignal.timeout(60_000), // never spin forever
      });
      if (!r.ok) throw new Error(`scan failed (${r.status})`);
      setCameras((await r.json()) as CameraInfo[]);
      setError(null);
    } catch (e) {
      setError(
        e instanceof DOMException && e.name === "TimeoutError"
          ? "camera scan timed out, see scripts/list_cameras.py"
          : e instanceof Error
            ? e.message
            : "backend unreachable",
      );
    } finally {
      setScanning(false);
    }
  }, []);

  useEffect(() => {
    scan();
  }, [scan]);

  // Poll status; release the camera when leaving Robocop mode.
  useEffect(() => {
    let disposed = false;
    const tick = async () => {
      try {
        const r = await fetch(`${API_URL}/api/robocop/status`, { cache: "no-store" });
        if (r.ok && !disposed) setStatus((await r.json()) as RobocopStatus);
      } catch {
        if (!disposed) setStatus(null);
      }
    };
    tick();
    const id = setInterval(tick, 1000);
    return () => {
      disposed = true;
      clearInterval(id);
      fetch(`${API_URL}/api/robocop/stop`, { method: "POST", keepalive: true }).catch(() => {});
    };
  }, []);

  const setMirror = (mirror: boolean) => {
    localStorage.setItem(MIRROR_KEY, mirror ? "1" : "0");
    act("/api/robocop/mirror", "POST", { mirror });
  };

  // The backend forgets the mirror setting when it restarts: re-apply the saved choice once.
  const mirrorSynced = useRef(false);
  useEffect(() => {
    if (!status || mirrorSynced.current) return;
    mirrorSynced.current = true;
    const saved = localStorage.getItem(MIRROR_KEY);
    if (saved !== null && (saved === "1") !== status.mirror) {
      act("/api/robocop/mirror", "POST", { mirror: saved === "1" });
    }
  }); // eslint-disable-line react-hooks/exhaustive-deps

  const act = async (path: string, method: "POST" | "DELETE", body?: unknown) => {
    try {
      const r = await send(path, method, body);
      if (!r.ok) throw new Error(`request failed (${r.status})`);
      setError(null);
      if (["/camera", "/stop", "/method", "/mirror", "/prompt", "/ai", "/emotion"].some((p) => path.includes(p))) {
        setStatus((await r.json()) as RobocopStatus);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "request failed");
    }
  };

  // ---- drawing the target box ----
  const norm = (e: React.PointerEvent): { x: number; y: number } => {
    const rect = viewRef.current!.getBoundingClientRect();
    return {
      x: clamp01((e.clientX - rect.left) / rect.width),
      y: clamp01((e.clientY - rect.top) / rect.height),
    };
  };
  const onDown = (e: React.PointerEvent) => {
    if (status?.state !== "streaming" || status.needs_selection === false) return; // AI finds it itself
    e.currentTarget.setPointerCapture(e.pointerId);
    const p = norm(e);
    setDrag({ x0: p.x, y0: p.y, x1: p.x, y1: p.y });
  };
  const onMove = (e: React.PointerEvent) => {
    if (!drag) return;
    const p = norm(e);
    setDrag({ ...drag, x1: p.x, y1: p.y });
  };
  const onUp = () => {
    if (!drag) return;
    const x = Math.min(drag.x0, drag.x1);
    const y = Math.min(drag.y0, drag.y1);
    const w = Math.abs(drag.x1 - drag.x0);
    const h = Math.abs(drag.y1 - drag.y0);
    setDrag(null);
    if (w < MIN_DRAG || h < MIN_DRAG || x >= 1 || y >= 1) return;
    act("/api/robocop/target", "POST", { x, y, w, h });
  };

  const streaming = status?.state === "streaming";
  const aspect = meta ? meta.width / meta.height : 4 / 3;
  const target = meta?.target ?? null;
  const locked = meta?.state === "locked" && target !== null;
  // Targeting lines: invisible until a target is found, then they slide in from the bottom-left.
  const { aim, phase } = useAim(
    locked && target && meta ? { x: (target.cx / meta.width) * 100, y: (target.cy / meta.height) * 100 } : null,
  );
  const placeholder =
    conn !== "open"
      ? "Connecting to backend…"
      : !status || status.state === "stopped"
        ? "Choose a camera"
        : status.state === "connecting"
          ? "Opening camera…"
          : status.state === "disconnected"
            ? `Camera problem${status.error ? `: ${status.error}` : ""}`
            : null;

  return (
    <>
      <main className="main">
        <div
          ref={viewRef}
          className="view robocop-view corners"
          style={{ aspectRatio: String(aspect) }}
          onPointerDown={onDown}
          onPointerMove={onMove}
          onPointerUp={onUp}
        >
          <canvas ref={canvasRef} className={`thermal-canvas${film ? " film" : ""}`} width={640} height={480} />
          {streaming && (
            <ViewHud
              items={[
                status?.camera_index != null ? `cam ${status.camera_index}` : null,
                meta && `${meta.width}×${meta.height}`,
                meta && `${meta.fps.toFixed(0)} fps`,
                status?.emotion?.calibrating ? "calibrating" : null,
              ]}
            />
          )}
          {streaming && meta && (
            <RobocopOverlay meta={meta} status={status} drag={drag} locked={locked} aim={aim} phase={phase} verdict={verdict} showRaw={showRaw} />
          )}
          {film && <div className="crt" />}
          {placeholder && <div className="placeholder">{placeholder}</div>}
        </div>

        <RobocopControls
          status={status}
          cameras={cameras}
          scanning={scanning}
          error={error}
          streaming={streaming}
          film={film}
          onFilm={(v) => {
            setFilm(v);
            localStorage.setItem(FILM_KEY, v ? "1" : "0");
          }}
          verdict={verdict}
          onVerdict={(v) => {
            setVerdict(v);
            localStorage.setItem(VERDICT_KEY, v ? "1" : "0");
          }}
          showRaw={showRaw}
          onShowRaw={setShowRaw}
          onMirror={setMirror}
          onScan={scan}
          act={act}
        />
      </main>
      <ModelConsent />
      <RobocopStatusBar conn={conn} status={status} meta={meta} streaming={streaming} locked={locked} placeholder={placeholder} />
    </>
  );
}
