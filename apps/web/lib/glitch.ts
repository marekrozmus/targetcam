/**
 * Signal glitches for the Predator view: now and then the picture tears for a moment, like an unstable video feed.
 * `planBurst` only decides what a burst looks like (pure, testable); PredatorGlitch draws it.
 */

export interface Slice {
  y: number; // top, 0..1 of the picture height
  h: number; // height, 0..1
  dx: number; // sideways shift, -1..1 of the picture width
}

export interface Burst {
  durationMs: number;
  /** Torn bands: each is the picture shifted sideways. */
  slices: Slice[];
  /** Thin bright interference lines, as positions 0..1. */
  lines: number[];
  /** A short dark drop-out in the middle of the burst. */
  dropout: boolean;
}

export const MIN_GAP_MS = 2500;
export const MAX_GAP_MS = 9000;

/** Time until the next burst. */
export function nextGapMs(rand: () => number): number {
  return MIN_GAP_MS + rand() * (MAX_GAP_MS - MIN_GAP_MS);
}

export function planBurst(rand: () => number): Burst {
  const n = 2 + Math.floor(rand() * 4); // 2..5 bands
  const slices: Slice[] = Array.from({ length: n }, () => {
    const h = 0.015 + rand() * 0.09;
    return { y: rand() * (1 - h), h, dx: (rand() < 0.5 ? -1 : 1) * (0.02 + rand() * 0.12) };
  });
  const lines = Array.from({ length: Math.floor(rand() * 4) }, () => rand());
  return { durationMs: 120 + rand() * 260, slices, lines, dropout: rand() < 0.25 };
}

/** How strong the burst is `t` (0..1) of the way through: it builds up, flickers and dies away. */
export function burstLevel(t: number, step: number): number {
  if (t <= 0 || t >= 1) return 0;
  const envelope = Math.sin(Math.PI * t);
  return step % 2 === 0 ? envelope : envelope * 0.35; // flicker between frames
}
