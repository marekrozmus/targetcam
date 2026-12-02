"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { API_URL } from "./api";
import type { CameraInfo, RobocopStatus } from "./types";

export const MIRROR_KEY = "targetcam.robocop.mirror"; // shared with Robocop mode: it is one setting

/**
 * The visible-light camera shared by Robocop and Terminator mode (backend: /api/robocop/*): finds the
 * cameras, starts and stops one, follows its status, and releases it when the mode is left.
 */
export function useVisibleCamera() {
  const [cameras, setCameras] = useState<CameraInfo[] | null>(null);
  const [scanning, setScanning] = useState(false);
  const [status, setStatus] = useState<RobocopStatus | null>(null);
  const [error, setError] = useState<string | null>(null);

  const scanCameras = useCallback(async () => {
    setScanning(true);
    try {
      const r = await fetch(`${API_URL}/api/robocop/cameras`, { cache: "no-store", signal: AbortSignal.timeout(60_000) });
      if (!r.ok) throw new Error(`camera scan failed (${r.status})`);
      setCameras((await r.json()) as CameraInfo[]);
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : "backend unreachable");
    } finally {
      setScanning(false);
    }
  }, []);

  useEffect(() => {
    scanCameras();
  }, [scanCameras]);

  // Follow the status; release the camera when this mode is left.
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

  const post = useCallback(async (path: string, body?: unknown): Promise<RobocopStatus | null> => {
    try {
      const r = await fetch(`${API_URL}${path}`, {
        method: "POST",
        headers: body ? { "Content-Type": "application/json" } : undefined,
        body: body ? JSON.stringify(body) : undefined,
      });
      if (!r.ok) throw new Error(`request failed (${r.status})`);
      setError(null);
      const s = (await r.json()) as RobocopStatus;
      setStatus(s);
      return s;
    } catch (e) {
      setError(e instanceof Error ? e.message : "request failed");
      return null;
    }
  }, []);

  const select = useCallback((index: number) => post("/api/robocop/camera", { index }), [post]);
  const stop = useCallback(() => post("/api/robocop/stop"), [post]);
  const setMirror = useCallback(
    (mirror: boolean) => {
      localStorage.setItem(MIRROR_KEY, mirror ? "1" : "0");
      return post("/api/robocop/mirror", { mirror });
    },
    [post],
  );

  // The backend forgets the mirror setting when it restarts: re-apply the saved choice once.
  const synced = useRef(false);
  useEffect(() => {
    if (!status || synced.current) return;
    synced.current = true;
    const saved = localStorage.getItem(MIRROR_KEY);
    if (saved !== null && (saved === "1") !== status.mirror) post("/api/robocop/mirror", { mirror: saved === "1" });
  }, [status, post]);

  return { cameras, scanning, scanCameras, status, error, select, stop, setMirror };
}
