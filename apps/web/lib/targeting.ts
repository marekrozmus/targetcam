import type { FrameMeta } from "./types";

/**
 * The Predator's targeting, modelled on the film clip "Predator Laser triangulation" (frames in reference/predator):
 *  1. a deep red bar rises from the bottom, two slanted bars sweep in from the top corners and form a huge triangle,
 *  2. the triangle contracts quickly over the target while its bars thin out,
 *  3. it turns into a thin pale-cyan outline that blinks (the lock),
 *  4. three translucent red beams run in from the bottom-left corner to three small pink dots on the target.
 * Everything here is a pure function of time, so it can be tested and replayed ("Retarget").
 * Units: the picture is 100 wide and `height` tall (height = 100 / aspect ratio).
 */

/** The hottest spot must be at least this much hotter than the coldest for there to be anything to aim at. */
export const ACQUIRE_SPREAD_C = 5.5;
/** Once locked on, the target is kept until the spread falls below this (so it does not flicker at the limit). */
export const RELEASE_SPREAD_C = 4;

/** Width of the gap between the two slanted bars at the apex (picture units). */
const APEX_GAP = 1.6;
/** Gap between the base bar and the lower ends of the slanted bars. */
const BAR_GAP = 0.9;

/** Milliseconds from the start of a targeting run. */
export const TIMELINE = {
  SLAB_RISE: 350, // a solid red slab grows up from the bottom edge (it is there from the very first frame)
  MORPH_END: 700, // ... and narrows into the triangle's base bar, which floats above the bottom
  SIDES_START: 150, // the two side bars sweep in from the top corners ...
  SIDES_END: 950, // ... and have arrived
  CONTRACT_START: 950, // the triangle contracts onto the target ...
  CONTRACT_END: 1580,
  CYAN_START: 1540, // red turns pale cyan
  CYAN_END: 1640,
  BLINK_START: 1640, // the lock blinks
  BLINK_END: 2140,
  BEAMS_START: 1950, // the beams fade in
  BEAMS_FULL: 2550,
  FADE_START: 2350, // the triangle settles to a faint outline
  FADE_END: 2850,
} as const;
/** After this the animation is over and only follows the target. */
export const RUN_MS = TIMELINE.FADE_END;

export const COLORS = {
  // The film's bars measure (106, 2, 15), a deep red that stands out on its bright blue picture. Our thermal picture is
  // dark, so the same hue is brightened to keep the contrast.
  bar: [176, 8, 28],
  outline: [143, 239, 255], // pale cyan
  beam: [190, 12, 42], // translucent crimson
  dot: [209, 61, 108], // crimson pink
} as const;

export interface Pt {
  x: number;
  y: number;
}
export interface Bar {
  points: string; // SVG polygon points
  opacity: number;
}
export interface TargetFrame {
  bars: Bar[]; // bottom, left, right
  cyan: number; // 0 = red, 1 = pale cyan
  triangleOpacity: number; // the blink and the final fade
  thickness: number; // current bar thickness (picture width = 100)
  beams: string[]; // SVG polygon points of the three beams
  beamsOpacity: number;
  dots: Pt[];
  dotsOpacity: number;
}

const clamp01 = (x: number) => Math.min(1, Math.max(0, x));
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
const ease = (x: number) => (x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2);
/** Fast at first, then settling: the film's triangle is half way in after a fifth of the contraction. */
const easeOut = (x: number) => 1 - Math.pow(1 - x, 2.5);
const lerpPt = (a: Pt, b: Pt, t: number): Pt => ({ x: lerp(a.x, b.x, t), y: lerp(a.y, b.y, t) });
const shift = (p: Pt, dx: number, dy: number): Pt => ({ x: p.x + dx, y: p.y + dy });
const fmt = (n: number) => n.toFixed(2);

const fmt1 = (p: Pt) => `${p.x.toFixed(2)},${p.y.toFixed(2)}`;
const poly = (...pts: Pt[]) => pts.map(fmt1).join(" ");

/** Where two lines (point + direction) cross. */
function intersect(p1: Pt, d1: Pt, p2: Pt, d2: Pt): Pt {
  const det = d1.x * d2.y - d1.y * d2.x || 1e-9;
  const t = ((p2.x - p1.x) * d2.y - (p2.y - p1.y) * d2.x) / det;
  return { x: p1.x + d1.x * t, y: p1.y + d1.y * t };
}

export interface Corners {
  a: Pt; // apex
  l: Pt; // base left
  r: Pt; // base right
}

/** A line offset outward from the edge p-q (away from `centre`) by `d`: a point on it and its direction. */
function offsetEdge(p: Pt, q: Pt, centre: Pt, d: number) {
  const dir = { x: q.x - p.x, y: q.y - p.y };
  const len = Math.hypot(dir.x, dir.y) || 1;
  let n = { x: -dir.y / len, y: dir.x / len };
  if (((p.x + q.x) / 2 - centre.x) * n.x + ((p.y + q.y) / 2 - centre.y) * n.y < 0) n = { x: -n.x, y: -n.y };
  return { p: { x: p.x + n.x * d, y: p.y + n.y * d }, dir };
}

/**
 * The three bars around the inner triangle `t`: the two slanted bars are `dSide` thick and the base bar `dBase`.
 * The bars do NOT touch each other (like in the film): the base bar is a trapezoid whose ends are cut along the
 * slanted bars' inner edges (like the film's base bar), the slanted bars stop short of each other at the apex.
 * Each polygon lists its corners.
 */
export function barPolygons(t: Corners, dSide: number, dBase: number) {
  const c = { x: (t.a.x + t.l.x + t.r.x) / 3, y: (t.a.y + t.l.y + t.r.y) / 3 };
  const leftOuter = offsetEdge(t.a, t.l, c, dSide);
  const rightOuter = offsetEdge(t.a, t.r, c, dSide);
  const baseOuter = offsetEdge(t.l, t.r, c, dBase);
  const leftInner = { p: t.a, dir: { x: t.l.x - t.a.x, y: t.l.y - t.a.y } };
  const rightInner = { p: t.a, dir: { x: t.r.x - t.a.x, y: t.r.y - t.a.y } };
  // like in the film the two slanted bars do not meet at the top: each is cut by a vertical line, leaving a gap
  const gap = APEX_GAP / 2;
  const at = (l: { p: Pt; dir: Pt }, x: number): Pt => ({ x, y: l.p.y + ((x - l.p.x) / (l.dir.x || 1e-9)) * l.dir.y });
  const lx = t.a.x - gap;
  const rx = t.a.x + gap;
  const leftTop = [at(leftInner, lx), at(leftOuter, lx)];
  const rightTop = [at(rightInner, rx), at(rightOuter, rx)];
  const lb = intersect(leftInner.p, leftInner.dir, baseOuter.p, baseOuter.dir); // inner edge meets the base's outer edge
  const rb = intersect(rightInner.p, rightInner.dir, baseOuter.p, baseOuter.dir);
  // ... and they stop short of the base bar too: none of the three bars touches another (as in the film)
  const atY = (l: { p: Pt; dir: Pt }, y: number): Pt => ({ x: l.p.x + ((y - l.p.y) / (l.dir.y || 1e-9)) * l.dir.x, y });
  const yl = t.l.y - BAR_GAP;
  const yr = t.r.y - BAR_GAP;
  return {
    base: [t.l, t.r, rb, lb],
    left: [leftTop[0], atY(leftInner, yl), atY(leftOuter, yl), leftTop[1]],
    right: [rightTop[0], atY(rightInner, yr), atY(rightOuter, yr), rightTop[1]],
  };
}

/**
 * The inner triangle (the window the target is seen through) at the start and at the end of the contraction.
 * At the start its apex is far above the picture, like in the film where the side bars are huge slanted slabs.
 */
export function triangleCorners(target: Pt, height: number): { start: Corners; end: Corners } {
  // the film's window at the start: about as wide as it is tall (62 by 54 units), apex above the picture. In widths,
  // not fractions of the height, so the shape is the same in every picture format.
  const start = { a: { x: 50, y: -12 }, l: { x: 19, y: 42 }, r: { x: 81, y: 42 } };
  const end = { a: { x: target.x, y: target.y - 12 }, l: { x: target.x - 14, y: target.y + 6 }, r: { x: target.x + 14, y: target.y + 6 } };
  return { start, end };
}

/** The three dots on the target, a small triangle. */
export function dotPositions(target: Pt): Pt[] {
  return [
    { x: target.x, y: target.y - 1.0 },
    { x: target.x + 0.9, y: target.y + 0.55 },
    { x: target.x - 0.9, y: target.y + 0.55 },
  ];
}

/** Everything on screen `t` milliseconds after targeting started, for a target at `target` (picture units). */
export function frameAt(t: number, target: Pt, height: number): TargetFrame {
  const T = TIMELINE;
  const { start, end } = triangleCorners(target, height);

  const progress = clamp01((t - T.CONTRACT_START) / (T.CONTRACT_END - T.CONTRACT_START));
  const contract = easeOut(progress);
  const inner: Corners = { a: lerpPt(start.a, end.a, contract), l: lerpPt(start.l, end.l, contract), r: lerpPt(start.r, end.r, contract) };
  // The bars are huge slabs at first and thin out fast, then gently. Measured in the film (share of the picture width):
  // about 31% at the start, 8% a fifth of the way in, 5% at 45%, 3% at 64%, then a thin outline of about 0.6%.
  const thin = 12.2 * Math.pow(1 - progress, 1.6) + 19 * Math.pow(Math.max(0, 1 - progress / 0.28), 2);
  const thickness = 0.9 + thin;
  const bars3 = barPolygons(inner, thickness, 0.9 + 0.4 * thin);

  // the base bar starts as a full-width slab that grows up from the bottom edge, then narrows into the triangle's base
  const slabH = lerp(0.2, 0.3, ease(clamp01(t / T.SLAB_RISE))) * height;
  const slab = [{ x: -5, y: height - slabH }, { x: 105, y: height - slabH }, { x: 105, y: height + 3 }, { x: -5, y: height + 3 }];
  const morph = ease(clamp01((t - T.SLAB_RISE) / (T.MORPH_END - T.SLAB_RISE)));
  const base = slab.map((p, i) => lerpPt(p, bars3.base[i], morph));

  // the side bars arrive from outside the picture, from the top corners
  const rl = clamp01((t - T.SIDES_START) / (T.SIDES_END - T.SIDES_START));
  const rr = clamp01((t - T.SIDES_START - 60) / (T.SIDES_END - T.SIDES_START - 60)); // a moment later, arrives at the same time
  const leftIn = 1 - ease(rl);
  const rightIn = 1 - ease(rr);
  const moved = (pts: Pt[], dx: number, dy: number) => pts.map((p) => shift(p, dx, dy));
  const bars: Bar[] = [
    { points: poly(...base), opacity: 1 },
    { points: poly(...moved(bars3.left, -leftIn * 45, -leftIn * 0.3 * height)), opacity: clamp01(rl * 3) },
    { points: poly(...moved(bars3.right, rightIn * 45, -rightIn * 0.3 * height)), opacity: clamp01(rr * 3) },
  ];

  const cyan = clamp01((t - T.CYAN_START) / (T.CYAN_END - T.CYAN_START));
  let triangleOpacity = 1;
  if (t >= T.BLINK_START && t < T.BLINK_END) triangleOpacity = Math.floor((t - T.BLINK_START) / 100) % 2 === 1 ? 0.25 : 1;
  if (t >= T.FADE_START) triangleOpacity = lerp(1, 0.45, clamp01((t - T.FADE_START) / (T.FADE_END - T.FADE_START)));

  // the beams run from the bottom-left corner to the three dots
  const dots = dotPositions(target);
  const origins: Pt[] = [{ x: -6, y: 0.93 * height }, { x: 3, y: 1.03 * height }, { x: -10, y: 0.8 * height }];
  const beams = dots.map((d, i) => {
    const o = origins[i];
    const dx = d.x - o.x;
    const dy = d.y - o.y;
    const len = Math.hypot(dx, dy) || 1;
    const nx = -dy / len;
    const ny = dx / len;
    const [w0, w1] = [5, 0.5];
    const p = [
      { x: o.x + (nx * w0) / 2, y: o.y + (ny * w0) / 2 },
      { x: o.x - (nx * w0) / 2, y: o.y - (ny * w0) / 2 },
      { x: d.x - (nx * w1) / 2, y: d.y - (ny * w1) / 2 },
      { x: d.x + (nx * w1) / 2, y: d.y + (ny * w1) / 2 },
    ];
    return p.map((q) => `${fmt(q.x)},${fmt(q.y)}`).join(" ");
  });
  const beamsOpacity = 0.5 * clamp01((t - T.BEAMS_START) / (T.BEAMS_FULL - T.BEAMS_START));
  const dotsOpacity = clamp01((t - T.BEAMS_START - 200) / (T.BEAMS_FULL - T.BEAMS_START - 200));

  return { bars, cyan, triangleOpacity, thickness, beams, beamsOpacity, dots, dotsOpacity };
}

/** `rgb(...)` for a colour between two of `COLORS`. */
export function mixColor(a: readonly number[], b: readonly number[], t: number): string {
  return `rgb(${[0, 1, 2].map((i) => Math.round(lerp(a[i], b[i], t))).join(",")})`;
}

// ---------------------------------------------------------------- when is there a target?

/** Is there a target in this frame? `had` says whether there was one before (hysteresis). */
export function hasTarget(meta: Pick<FrameMeta, "min" | "max"> | null, had = false): boolean {
  if (!meta) return false;
  return meta.max - meta.min >= (had ? RELEASE_SPREAD_C : ACQUIRE_SPREAD_C);
}

/** Position of the hottest (or coldest) point as percent of the picture. */
export type Aim = "hottest" | "coldest";

export function targetPercent(meta: Pick<FrameMeta, "max_xy" | "min_xy" | "width" | "height">, aim: Aim = "hottest"): Pt {
  const xy = aim === "coldest" ? meta.min_xy : meta.max_xy;
  return { x: ((xy[0] + 0.5) / meta.width) * 100, y: ((xy[1] + 0.5) / meta.height) * 100 };
}

/** Percent of the picture to picture units (width 100, height `100 / aspect`). */
export function toUnits(p: Pt, aspect: number): Pt {
  return { x: p.x, y: (p.y / 100) * (100 / aspect) };
}
