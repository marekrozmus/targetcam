/**
 * Made-up alien glyphs for the Predator HUD (the film's script is not a font we can use). Each glyph is a handful of
 * strokes on a small grid, drawn as one SVG path; the same seed always gives the same glyph.
 */

export const GLYPH_W = 4;
export const GLYPH_H = 6;

/** Small deterministic random generator (mulberry32). */
export function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** SVG path (in a `GLYPH_W` x `GLYPH_H` box) of the glyph for `seed`: a vertical spine with a few bars and diagonals. */
export function glyphPath(seed: number): string {
  const r = rng(seed * 7919 + 13);
  const parts: string[] = [];
  const stem = 1 + Math.floor(r() * 2);
  const top = Math.floor(r() * 2);
  const bottom = GLYPH_H - Math.floor(r() * 2);
  parts.push(`M${stem} ${top}V${bottom}`);
  const strokes = 2 + Math.floor(r() * 3);
  for (let i = 0; i < strokes; i++) {
    const y = Math.floor(r() * (GLYPH_H + 1));
    const x2 = Math.floor(r() * (GLYPH_W + 1));
    const y2 = r() < 0.5 ? y : Math.floor(r() * (GLYPH_H + 1));
    parts.push(`M${stem} ${y}L${x2} ${y2}`);
  }
  if (r() < 0.5) parts.push(`M${GLYPH_W} ${top}V${top + 1.5}`);
  return parts.join("");
}

/** A row of `n` glyph seeds. */
export function glyphRow(n: number, seed: number): number[] {
  const r = rng(seed);
  return Array.from({ length: n }, () => Math.floor(r() * 4096));
}

/** The row after one step: a few glyphs are replaced (the strip flickers rather than redraws). */
export function stepRow(row: number[], seed: number): number[] {
  const r = rng(seed);
  const next = row.slice();
  const changes = 1 + Math.floor(r() * 3);
  for (let i = 0; i < changes; i++) next[Math.floor(r() * next.length)] = Math.floor(r() * 4096);
  return next;
}
