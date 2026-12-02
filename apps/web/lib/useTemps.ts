"use client";

import { useEffect, useState } from "react";
import { API_URL } from "./api";

export interface TempGrid {
  data: Float32Array; // row-major deg C, already mirrored/rotated like the image
  width: number;
  height: number;
  seq: number;
}

/**
 * Polls GET /api/temps (about 10 Hz) while `active`. When it becomes inactive
 * (e.g. paused) the last grid is kept, so readouts stay in sync with the frozen image.
 */
export function useTemps(active: boolean, intervalMs = 100): TempGrid | null {
  const [grid, setGrid] = useState<TempGrid | null>(null);

  useEffect(() => {
    if (!active) return;
    let disposed = false;
    let busy = false;

    const tick = async () => {
      if (busy) return;
      busy = true;
      try {
        const r = await fetch(`${API_URL}/api/temps`, { cache: "no-store" });
        if (r.ok) {
          const buf = await r.arrayBuffer();
          const width = Number(r.headers.get("X-Width"));
          const height = Number(r.headers.get("X-Height"));
          const seq = Number(r.headers.get("X-Seq"));
          if (!disposed && width > 0 && height > 0 && buf.byteLength === width * height * 4) {
            setGrid({ data: new Float32Array(buf), width, height, seq });
          }
        }
      } catch {
        // backend offline: keep the old grid
      } finally {
        busy = false;
      }
    };

    tick();
    const id = setInterval(tick, intervalMs);
    return () => {
      disposed = true;
      clearInterval(id);
    };
  }, [active, intervalMs]);

  return grid;
}
