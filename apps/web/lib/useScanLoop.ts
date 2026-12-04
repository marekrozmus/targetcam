"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { API_URL } from "./api";
import type { ScanResult } from "./types";

/** The mesh is drawn from the top to the bottom of the picture in this many ms; a pass is never shorter, a slow scan makes it longer. */
export const DRAW_MS = 700;

interface ScanState {
  result: ScanResult | null; // what the latest finished scan found
  previous: ScanResult | null; // the scan before it, still shown until the new mesh has been drawn over it, row by row
  cycle: number; // counts passes: restarts the drawing of the mesh
  firstKey: number; // counts "first result after nothing": the screen text types out only then
}

const EMPTY: ScanState = { result: null, previous: null, cycle: 0, firstKey: 0 };
const sleep = (ms: number) => new Promise((done) => setTimeout(done, ms));

async function requestScan(words: string): Promise<ScanResult> {
  const r = await fetch(`${API_URL}/api/robocop/scan`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ words }),
  });
  const body = await r.json().catch(() => null);
  if (!r.ok) throw new Error(typeof body?.detail === "string" ? body.detail : `scan failed (${r.status})`);
  return body as ScanResult;
}

/**
 * The Terminator scanner: while running it searches the picture again and again, the next scan starting as soon as the
 * last one is in. Every result is drawn from the top to the bottom in DRAW_MS (a wireframe that builds up row by row, no
 * visible line), over the previous marks, which disappear row by row as the new ones appear. The words are read at the start of every scan, so they can be changed on the fly.
 * An error (a model that is not downloaded yet, no picture) stops the loop and is reported.
 */
export function useScanLoop(words: string) {
  const [state, setState] = useState<ScanState>(EMPTY);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const wordsRef = useRef(words);
  useEffect(() => {
    wordsRef.current = words;
  }, [words]);

  useEffect(() => {
    if (!running) return;
    let stopped = false;
    (async () => {
      setState((s) => (s.cycle === 0 || !s.result ? { ...s, cycle: s.cycle + 1 } : s)); // the first pass has nothing to draw yet
      while (!stopped) {
        const started = Date.now();
        let found: ScanResult;
        try {
          found = await requestScan(wordsRef.current);
        } catch (e) {
          if (!stopped) {
            setError(e instanceof Error ? e.message : "scan failed");
            setRunning(false);
          }
          return;
        }
        await sleep(Math.max(0, DRAW_MS - (Date.now() - started)));
        if (stopped) return;
        setState((s) => ({
          result: found,
          previous: s.result,
          cycle: s.cycle + 1,
          firstKey: s.result ? s.firstKey : s.firstKey + 1,
        }));
      }
    })();
    return () => {
      stopped = true;
    };
  }, [running]);

  const start = useCallback(() => {
    setError(null);
    setRunning(true);
  }, []);
  const stop = useCallback(() => setRunning(false), []);
  const clear = useCallback(() => setState((s) => ({ ...EMPTY, cycle: s.cycle })), []);

  return { ...state, running, error, start, stop, clear };
}
