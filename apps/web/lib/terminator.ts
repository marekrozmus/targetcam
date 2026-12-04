import type { ScanItem, ScanResult } from "./types";

// ---------------------------------------------------------------- the red picture
/**
 * Brightness -> colour of the T-800's red vision, measured from the reference frames
 * (reference/terminator_1.jpg and terminator_2.png): [brightness 0..1, R, G, B]. Shadows are black, mid tones a
 * deep red (G and B only about 15-20% of R), brighter areas turn salmon, only the very brightest parts (lamps, neon) go pale.
 */
export const RED_STOPS: [number, number, number, number][] = [
  [0.0, 6, 3, 1],
  [0.165, 42, 8, 5],
  [0.275, 69, 10, 7],
  [0.43, 109, 20, 15],
  [0.585, 150, 30, 23],
  [0.745, 188, 45, 37],
  [0.88, 225, 65, 55],
  [0.95, 247, 100, 96],
  [0.99, 250, 118, 112], // the brightest 22% of the film's pixels are still red-orange (G about 100)...
  [1.0, 252, 205, 200], // ...only the very top (lamps, neon) goes nearly white
];

/** One colour channel (0 = R, 1 = G, 2 = B) of the red mapping at brightness `t` (0..1), as 0..1. */
export function redAt(t: number, channel: 0 | 1 | 2): number {
  const x = Math.min(1, Math.max(0, t));
  for (let i = 1; i < RED_STOPS.length; i++) {
    const [t1, ...c1] = RED_STOPS[i];
    if (x <= t1) {
      const [t0, ...c0] = RED_STOPS[i - 1];
      const f = (x - t0) / (t1 - t0);
      return (c0[channel] + (c1[channel] - c0[channel]) * f) / 255;
    }
  }
  return RED_STOPS[RED_STOPS.length - 1][1 + channel] / 255;
}

/** Values for an SVG feFuncX type="table": the channel sampled at `n` evenly spaced brightness levels. */
export function redTable(channel: 0 | 1 | 2, n = 17): string {
  return Array.from({ length: n }, (_, i) => redAt(i / (n - 1), channel).toFixed(4)).join(" ");
}

// ---------------------------------------------------------------- wireframe meshes
export type MeshKind = "globe" | "lattice";

/** Faces get a globe-like mesh, everything else a flat lattice (like the grids in the film). */
export function meshKind(label: string): MeshKind {
  return ["face", "head", "eye"].includes(label.toLowerCase()) ? "globe" : "lattice";
}

const f1 = (v: number) => v.toFixed(1);

/** Wanted size of one mesh cell, in picture pixels: small objects keep a coarse mesh, big ones get more lines. */
export const MESH_CELL_PX = 15;
export interface Density {
  rows: number;
  cols: number;
}

/** How many mesh rows and columns an object of this size (picture pixels) gets: never fewer than the basic 9 x 7. */
export function meshDensity(w: number, h: number): Density {
  const clamp = (n: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, Math.round(n)));
  return { rows: clamp(h / MESH_CELL_PX, 9, 28), cols: clamp(w / MESH_CELL_PX, 7, 22) };
}

const evenly = (from: number, to: number, n: number) => Array.from({ length: n }, (_, i) => from + ((to - from) * i) / (n - 1));

/**
 * Wireframe in a 0..100 box, as SVG path strings. "globe": the front half of a sphere (latitude and longitude lines),
 * tilted a little so it reads as 3D. "lattice": a plain grid.
 */
export function meshPaths(kind: MeshKind, density?: Density): string[] {
  const paths: string[] = [];
  if (kind === "lattice") {
    const rows = density?.rows ?? 8;
    const cols = density?.cols ?? 8;
    for (let i = 0; i <= cols; i++) paths.push(`M ${f1((i / cols) * 100)} 0 L ${f1((i / cols) * 100)} 100`);
    for (let i = 0; i <= rows; i++) paths.push(`M 0 ${f1((i / rows) * 100)} L 100 ${f1((i / rows) * 100)}`);
    return paths;
  }
  const tilt = (18 * Math.PI) / 180;
  const point = (lat: number, lon: number) => ({
    x: 50 + 50 * Math.cos(lat) * Math.sin(lon),
    y: 50 - 50 * (Math.sin(lat) * Math.cos(tilt) - Math.cos(lat) * Math.cos(lon) * Math.sin(tilt)),
    visible: Math.sin(lat) * Math.sin(tilt) + Math.cos(lat) * Math.cos(lon) * Math.cos(tilt) > 0,
  });
  const line = (pts: { x: number; y: number; visible: boolean }[]) => {
    let d = "";
    let pen = false;
    for (const p of pts) {
      if (!p.visible) {
        pen = false;
        continue;
      }
      d += `${pen ? "L" : "M"} ${f1(p.x)} ${f1(p.y)} `;
      pen = true;
    }
    return d.trim();
  };
  const deg = (d: number) => (d * Math.PI) / 180;
  // the basic globe has 5 parallels and 7 meridians; a bigger face gets more of both
  const lats = density ? evenly(-66, 66, Math.max(5, Math.round(density.rows * 0.6))) : [-60, -30, 0, 30, 60];
  const lons = density ? evenly(-78, 78, Math.max(7, Math.round(density.cols * 0.9))) : [-75, -50, -25, 0, 25, 50, 75];
  for (const lat of lats) {
    const pts = [];
    for (let lon = -90; lon <= 90; lon += 6) pts.push(point(deg(lat), deg(lon)));
    paths.push(line(pts));
  }
  for (const lon of lons) {
    const pts = [];
    for (let lat = -90; lat <= 90; lat += 6) pts.push(point(deg(lat), deg(lon)));
    paths.push(line(pts));
  }
  return paths.filter((d) => d.length > 0);
}

// ---------------------------------------------------------------- a mesh that follows an outline
export type Pt = [number, number];
export interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
}

export function bounds(points: Pt[]): Box {
  const xs = points.map((p) => p[0]);
  const ys = points.map((p) => p[1]);
  const x = Math.min(...xs);
  const y = Math.min(...ys);
  return { x, y, w: Math.max(...xs) - x, h: Math.max(...ys) - y };
}

/** Where the polygon is crossed by the line `axis` = `value` ("y": a horizontal line), sorted (even-odd rule). */
export function crossings(points: Pt[], axis: "x" | "y", value: number): number[] {
  const a = axis === "y" ? 1 : 0; // coordinate that is fixed
  const b = 1 - a; // coordinate that is reported
  const out: number[] = [];
  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    const q = points[(i + 1) % points.length];
    if (p[a] <= value !== q[a] <= value) out.push(p[b] + ((value - p[a]) * (q[b] - p[b])) / (q[a] - p[a]));
  }
  return out.sort((m, n) => m - n);
}

/** Control points of the cubic Bezier from `p1` to `p2` that follows a Catmull-Rom spline through p0, p1, p2, p3. */
function curveControls(p0: Pt, p1: Pt, p2: Pt, p3: Pt): [Pt, Pt] {
  return [
    [p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6],
    [p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6],
  ];
}

/** A closed smooth curve through `points` (a Catmull-Rom spline, the same curve as `bezierPath`), as a dense polyline. */
export function smoothClosed(points: Pt[], steps = 8): Pt[] {
  const n = points.length;
  if (n < 3) return points;
  const out: Pt[] = [];
  for (let i = 0; i < n; i++) {
    const p0 = points[(i + n - 1) % n];
    const p1 = points[i];
    const p2 = points[(i + 1) % n];
    const p3 = points[(i + 2) % n];
    const [c1, c2] = curveControls(p0, p1, p2, p3);
    for (let k = 0; k < steps; k++) {
      const t = k / steps;
      const u = 1 - t;
      out.push([
        u * u * u * p1[0] + 3 * u * u * t * c1[0] + 3 * u * t * t * c2[0] + t * t * t * p2[0],
        u * u * u * p1[1] + 3 * u * u * t * c1[1] + 3 * u * t * t * c2[1] + t * t * t * p2[1],
      ]);
    }
  }
  return out;
}

/** SVG path of a closed smooth curve through `points`: one cubic Bezier ("C") per point-to-point stretch. */
export function bezierPath(points: Pt[]): string {
  const n = points.length;
  let d = `M ${f1(points[0][0])} ${f1(points[0][1])}`;
  for (let i = 0; i < n; i++) {
    const [c1, c2] = curveControls(points[(i + n - 1) % n], points[i], points[(i + 1) % n], points[(i + 2) % n]);
    const end = points[(i + 1) % n];
    d += ` C ${f1(c1[0])} ${f1(c1[1])} ${f1(c2[0])} ${f1(c2[1])} ${f1(end[0])} ${f1(end[1])}`;
  }
  return `${d} Z`;
}

/**
 * A wireframe that wraps an outline, like the mesh on the boots in the film: the outline itself, plus rows and columns
 * of a grid, each drawn only where it lies inside the shape, bowed a little so the shape looks rounded.
 * Returns the outline's bounding box (picture pixels) and SVG paths in a 0..100 box over that bounding box.
 */
export function outlineMesh(points: Pt[], rows = 9, cols = 7, smooth = false): { box: Box; paths: string[] } {
  // `smooth`: the outline is drawn as a round curve through its points (Bezier) instead of straight stretches, and the
  // grid lines are cut by that curve; an object with straight edges (a phone) keeps the polygon
  const curve = smooth && points.length >= 3 ? smoothClosed(points) : points;
  const box = bounds(curve);
  if (points.length < 3 || box.w < 1 || box.h < 1) return { box, paths: [] };
  const norm = (list: Pt[]): Pt[] => list.map(([x, y]) => [((x - box.x) / box.w) * 100, ((y - box.y) / box.h) * 100]);
  const n = norm(curve);
  const paths = [smooth ? bezierPath(norm(points)) : `M ${n.map(([x, y]) => `${f1(x)} ${f1(y)}`).join(" L ")} Z`];
  for (let i = 1; i < rows; i++) {
    const v = (i / rows) * 100;
    const xs = crossings(n, "y", v);
    for (let k = 0; k + 1 < xs.length; k += 2) {
      const [x0, x1] = [xs[k], xs[k + 1]];
      if (x1 - x0 < 1.5) continue;
      const sag = Math.min((x1 - x0) * 0.1, 100 - v + 3); // bows downward, like a ring seen from slightly above
      paths.push(`M ${f1(x0)} ${f1(v)} Q ${f1((x0 + x1) / 2)} ${f1(v + 2 * sag)} ${f1(x1)} ${f1(v)}`);
    }
  }
  for (let j = 1; j < cols; j++) {
    const u = (j / cols) * 100;
    const ys = crossings(n, "x", u);
    for (let k = 0; k + 1 < ys.length; k += 2) {
      const [y0, y1] = [ys[k], ys[k + 1]];
      if (y1 - y0 < 1.5) continue;
      const bow = ((u - 50) / 50) * (y1 - y0) * 0.1; // columns bulge outward from the middle
      paths.push(`M ${f1(u)} ${f1(y0)} Q ${f1(u + bow)} ${f1((y0 + y1) / 2)} ${f1(u)} ${f1(y1)}`);
    }
  }
  return { box, paths };
}

// ---------------------------------------------------------------- the data on the screen
export const pad = (n: number, width: number) => String(Math.max(0, Math.round(n))).padStart(width, "0").slice(-width);

/** Short label like the film's "VEHI": four capital letters. */
export function label4(label: string): string {
  return label.toUpperCase().replace(/[^A-Z0-9]/g, "").slice(0, 4);
}

export interface HudData {
  count: number;
  word: string; // short label of the first word looked for
  scanMode: string; // 5 digits
  priority: string; // 7 digits and a letter
  rows: string[]; // one per item (at most 3): label, x, y, score
  checksum: string; // 6 digits
  height: number; // height of the best item, in pixels
  pairs: [[string, string], [string, string]] | null; // the two number pairs beside the best item
}

/** The numbers shown on screen for a scan. Real values (positions, sizes, scores) in the film's number format. */
export function hudData(result: ScanResult): HudData {
  const items: ScanItem[] = result.items;
  const first = items[0];
  const stamp = Math.floor(result.ts * 1000);
  const sum = items.reduce((s, it) => s + it.x + it.y + it.w + it.h + it.score * 1000, 0);
  return {
    count: items.length,
    word: label4(result.words[0] ?? ""),
    scanMode: pad(stamp % 100000, 5),
    priority: `${pad(Math.floor(result.ts) % 10000000, 7)}D`,
    rows: items.slice(0, 3).map((it) => `${label4(it.label).padEnd(4, " ")} ${pad(it.x, 5)} ${pad(it.y, 5)} ${pad(it.score * 100, 2)}`),
    checksum: pad(Math.round(sum * 37), 6),
    height: first ? Math.round(first.h) : 0,
    pairs: first
      ? [
          [pad(first.x * 1000 + first.y, 6), pad(first.w * first.h, 6)],
          [pad((first.x + first.w / 2) * 1000 + first.y + first.h / 2, 6), pad(first.score * 1_000_000, 6)],
        ]
      : null,
  };
}
