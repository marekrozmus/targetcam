"use client";

import { useCallback, useEffect, useState } from "react";
import { API_URL } from "./api";
import type { ModelInfo } from "./types";

/** The models the backend knows and whether each is on disk, waiting for the user's OK or being downloaded. */
export function useModels(intervalMs = 1500) {
  const [models, setModels] = useState<ModelInfo[]>([]);

  useEffect(() => {
    let disposed = false;
    const tick = async () => {
      try {
        const r = await fetch(`${API_URL}/api/models`, { cache: "no-store" });
        if (r.ok && !disposed) setModels((await r.json()) as ModelInfo[]);
      } catch {
        /* backend not reachable: the rest of the page says so */
      }
    };
    tick();
    const id = setInterval(tick, intervalMs);
    return () => {
      disposed = true;
      clearInterval(id);
    };
  }, [intervalMs]);

  /** Agree to (`download`) or refuse (`decline`) fetching a model. */
  const answer = useCallback(async (key: string, what: "download" | "decline") => {
    try {
      const r = await fetch(`${API_URL}/api/models/${key}/${what}`, { method: "POST" });
      if (r.ok) setModels((await r.json()) as ModelInfo[]);
    } catch {
      /* the next poll shows the real state */
    }
  }, []);

  return { models, answer };
}
