"use client";

import { useCallback, useEffect, useState } from "react";
import { API_URL } from "./api";
import type { ModelInfo } from "./types";

/** The models the backend knows and whether each is on disk, waiting for the user's OK or being downloaded. */
export function useModels(intervalMs = 1500, fastMs = 300) {
  const [models, setModels] = useState<ModelInfo[]>([]);
  const downloading = models.some((m) => m.state === "downloading"); // poll quickly then: a small model is done in a second
  const every = downloading ? fastMs : intervalMs;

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
    const id = setInterval(tick, every);
    return () => {
      disposed = true;
      clearInterval(id);
    };
  }, [every]);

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
