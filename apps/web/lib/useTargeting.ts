"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { RUN_MS, hasTarget, targetPercent, type Aim, type Pt } from "./targeting";
import type { FrameMeta } from "./types";

/** How long the beams and dots stay after a manual "Retarget" on something that is not a real target. */
const MANUAL_HOLD_MS = 1500;

/**
 * Runs the Predator's targeting animation. A run starts when a target appears (something clearly hotter than the rest)
 * and ends when it is lost; `retarget()` starts one on demand so the animation can be watched again.
 * `startedAt` is the `performance.now()` of the run (null: no run) and `target` the hottest point in percent.
 */
export function useTargeting(meta: FrameMeta | null, enabled: boolean, aim: Aim = "hottest") {
  const had = useRef(false);
  const present = enabled && hasTarget(meta, had.current);
  had.current = present;

  const metaRef = useRef(meta);
  metaRef.current = meta;
  const presentRef = useRef(present);
  presentRef.current = present;

  const aimRef = useRef(aim);
  aimRef.current = aim;

  const [run, setRun] = useState<{ startedAt: number | null; frozen: Pt | null }>({ startedAt: null, frozen: null });

  useEffect(() => {
    // a target appears: a run starts; it is lost (or targeting is switched off): the run ends
    setRun(enabled && present ? { startedAt: performance.now(), frozen: null } : { startedAt: null, frozen: null });
  }, [enabled, present, aim]); // choosing the other point starts a new run

  // a manual run on a spot that is not a real target ends by itself, after the animation and a short hold
  useEffect(() => {
    if (run.frozen === null) return;
    const id = setTimeout(() => setRun({ startedAt: null, frozen: null }), RUN_MS + MANUAL_HOLD_MS);
    return () => clearTimeout(id);
  }, [run]);

  const retarget = useCallback(() => {
    const m = metaRef.current;
    if (!m) return;
    // on a real target it simply starts over; otherwise it aims at the hottest point as it is now
    setRun({ startedAt: performance.now(), frozen: presentRef.current ? null : targetPercent(m, aimRef.current) });
  }, []);

  const target = present && meta ? targetPercent(meta, aim) : run.frozen;
  return { startedAt: run.startedAt, target, retarget, canRetarget: enabled && meta !== null };
}
