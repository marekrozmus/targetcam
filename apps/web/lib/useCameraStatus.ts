"use client";

import { useEffect, useState } from "react";
import { API_URL } from "./api";
import type { CameraStatus } from "./types";

/** Polls GET /api/status; null means the backend itself is unreachable. */
export function useCameraStatus(intervalMs = 2000) {
  const [status, setStatus] = useState<CameraStatus | null>(null);

  useEffect(() => {
    let disposed = false;
    const tick = async () => {
      try {
        const r = await fetch(`${API_URL}/api/status`, { cache: "no-store" });
        if (!disposed) setStatus(r.ok ? ((await r.json()) as CameraStatus) : null);
      } catch {
        if (!disposed) setStatus(null);
      }
    };
    tick();
    const id = setInterval(tick, intervalMs);
    return () => {
      disposed = true;
      clearInterval(id);
    };
  }, [intervalMs]);

  return status;
}
