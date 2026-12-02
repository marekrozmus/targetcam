"use client";

import { useEffect, useState } from "react";

export type AimPhase = "hidden" | "arriving" | "tracking" | "reset";

export const SLIDE_MS = 450; // slide-in from the bottom-left corner (keep in sync with globals.css)
export const FADE_MS = 150;

const CORNER = { x: 0, y: 100 }; // percent of the picture: bottom-left

/**
 * Drives the targeting lines. `target` is the target position in percent, or null when nothing is found.
 *  hidden:   invisible, parked in the bottom-left corner
 *  arriving: target found, lines slide in from the corner (slow transition)
 *  tracking: lines follow the target closely (fast transition)
 *  reset:    just faded out, jumping back to the corner without a visible move
 */
export function useAim(target: { x: number; y: number } | null) {
  const [aim, setAim] = useState(CORNER);
  const [phase, setPhase] = useState<AimPhase>("hidden");
  const present = target !== null;

  useEffect(() => {
    const timers: ReturnType<typeof setTimeout>[] = [];
    if (present) {
      setPhase("arriving");
      timers.push(setTimeout(() => setPhase("tracking"), SLIDE_MS + 30));
    } else {
      setPhase("hidden"); // fades out where it is
      timers.push(
        setTimeout(() => {
          setPhase("reset");
          setAim(CORNER);
        }, FADE_MS + 20),
        setTimeout(() => setPhase("hidden"), FADE_MS + 80),
      );
    }
    return () => timers.forEach(clearTimeout);
  }, [present]);

  const x = target?.x;
  const y = target?.y;
  useEffect(() => {
    if (x !== undefined && y !== undefined) setAim({ x, y });
  }, [x, y]);

  return { aim, phase };
}
