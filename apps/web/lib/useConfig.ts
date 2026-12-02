"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { API_URL } from "./api";
import type { Config } from "./types";

const MIRROR_KEY = "targetcam.thermal.mirror"; // remembered in the browser; the backend forgets it on restart

async function errorText(r: Response): Promise<string> {
  try {
    const body = await r.json();
    const d = body?.detail;
    if (Array.isArray(d) && d[0]?.msg) return String(d[0].msg);
    if (typeof d === "string") return d;
  } catch {}
  return `request failed (${r.status})`;
}

/** Loads /api/config (retrying until the backend is up) and posts changes. */
export function useConfig() {
  const [config, setConfig] = useState<Config | null>(null);
  const [error, setError] = useState<string | null>(null);
  const ref = useRef<Config | null>(null);

  useEffect(() => {
    let disposed = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const load = async () => {
      try {
        const r = await fetch(`${API_URL}/api/config`, { cache: "no-store" });
        if (r.ok && !disposed) {
          const c = (await r.json()) as Config;
          ref.current = c;
          setConfig(c);
          return;
        }
      } catch {}
      if (!disposed) timer = setTimeout(load, 2000);
    };
    load();
    return () => {
      disposed = true;
      clearTimeout(timer);
    };
  }, []);

  const update = useCallback(async (patch: Partial<Config>) => {
    const prev = ref.current;
    if (!prev) return;
    const next = { ...prev, ...patch };
    ref.current = next;
    setConfig(next); // optimistic
    setError(null);
    try {
      const r = await fetch(`${API_URL}/api/config`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(next),
      });
      if (!r.ok) throw new Error(await errorText(r));
      if (patch.mirror !== undefined) localStorage.setItem(MIRROR_KEY, patch.mirror ? "1" : "0");
    } catch (e) {
      ref.current = prev; // revert
      setConfig(prev);
      setError(e instanceof Error ? e.message : "request failed");
    }
  }, []);

  // Re-apply the remembered mirror choice once (the backend starts with mirror off).
  const mirrorSynced = useRef(false);
  useEffect(() => {
    if (!config || mirrorSynced.current) return;
    mirrorSynced.current = true;
    const saved = localStorage.getItem(MIRROR_KEY);
    if (saved !== null && (saved === "1") !== config.mirror) update({ mirror: saved === "1" });
  }, [config, update]);

  return { config, update, error };
}
