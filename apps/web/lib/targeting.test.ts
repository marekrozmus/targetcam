import assert from "node:assert/strict";
import { test } from "node:test";
import {
  ACQUIRE_SPREAD_C, RELEASE_SPREAD_C, RUN_MS, TIMELINE as T, barPolygons, dotPositions, frameAt, hasTarget, mixColor,
  targetPercent, toUnits, triangleCorners, type Pt,
} from "./targeting.ts";

const H = 75; // a 4:3 picture: 100 wide, 75 tall
const target: Pt = { x: 60, y: 30 };
const pts = (points: string): Pt[] => points.split(" ").map((p) => { const [x, y] = p.split(",").map(Number); return { x, y }; });
const bbox = (polys: string[]) => {
  const v = polys.flatMap(pts);
  const xs = v.map((p) => p.x);
  const ys = v.map((p) => p.y);
  return { w: Math.max(...xs) - Math.min(...xs), h: Math.max(...ys) - Math.min(...ys), cx: (Math.max(...xs) + Math.min(...xs)) / 2, top: Math.min(...ys) };
};
/** How many corner points two polygons have in common (within rounding). */
const shared = (a: string, b: string) => pts(a).filter((p) => pts(b).some((q) => Math.hypot(p.x - q.x, p.y - q.y) < 0.02)).length;
const frame = (t: number) => frameAt(t, target, H);

test("a target exists only when something is clearly hotter than the rest, with hysteresis", () => {
  assert.equal(hasTarget(null), false);
  assert.equal(hasTarget({ min: 20, max: 22 }), false, "a flat room has nothing to aim at");
  assert.equal(hasTarget({ min: 20, max: 20 + ACQUIRE_SPREAD_C }), true);
  const dip = { min: 20, max: 20 + (ACQUIRE_SPREAD_C + RELEASE_SPREAD_C) / 2 };
  assert.equal(hasTarget(dip, false), false, "not acquired from a spread between the limits");
  assert.equal(hasTarget(dip, true), true, "but not lost because of it");
  assert.equal(hasTarget({ min: 20, max: 20 + RELEASE_SPREAD_C - 0.1 }, true), false);
});

test("the hottest point and the unit conversion", () => {
  const m = { max_xy: [127, 95] as [number, number], min_xy: [0, 0] as [number, number], width: 256, height: 192 };
  const p = targetPercent(m);
  assert.ok(Math.abs(p.x - 50) < 0.5 && Math.abs(p.y - 50) < 0.5);
  const c = targetPercent(m, "coldest");
  assert.ok(c.x < 1 && c.y < 1, "the coldest point is aimed at when asked");
  assert.deepEqual(toUnits({ x: 50, y: 50 }, 4 / 3), { x: 50, y: 37.5 });
});

test("it starts with a solid red slab along the bottom, not a thin line", () => {
  const f = frame(0);
  assert.equal(f.bars[0].opacity, 1, "visible from the very first frame");
  const slab = bbox([f.bars[0].points]);
  assert.ok(slab.w >= 100, `full width (${slab.w})`);
  assert.ok(slab.h >= 0.18 * H, `already about a fifth of the picture tall (${(slab.h / H).toFixed(2)})`);
  assert.ok(f.bars[1].opacity === 0 && f.bars[2].opacity === 0, "the side bars are not there yet");
  assert.equal(f.beamsOpacity, 0);
});

test("the slab grows upwards, then narrows into the base while the side bars sweep in", () => {
  const grown = bbox([frame(T.SLAB_RISE).bars[0].points]);
  assert.ok(grown.h > bbox([frame(0).bars[0].points]).h + 2, "taller after the rise");
  assert.ok(grown.top < 0.75 * H, "its top edge has come up");
  const mid = frame(T.SIDES_START + 150);
  assert.ok(mid.bars[1].opacity > 0 && mid.bars[2].opacity > 0, "side bars are arriving");
  assert.ok(mid.bars[2].opacity <= mid.bars[1].opacity, "the right one a moment later");
  const done = frame(T.SIDES_END);
  assert.ok(done.bars.every((b) => b.opacity === 1));
  assert.ok(bbox([frame(T.MORPH_END).bars[0].points]).w < 80, "the slab has become the narrower base bar before the contraction");
  assert.ok(bbox([done.bars[0].points]).w < 80);
  // no jump while the slab turns into the base bar
  const before = pts(frame(T.SLAB_RISE + 20).bars[0].points);
  const after = pts(frame(T.SLAB_RISE + 40).bars[0].points);
  assert.ok(before.every((p, i) => Math.hypot(p.x - after[i].x, p.y - after[i].y) < 4), "smooth");
});

test("the three bars never touch one another once the triangle has formed", () => {
  for (let t = T.SIDES_END; t <= RUN_MS + 500; t += 25) {
    const [bottom, left, right] = frame(t).bars.map((b) => b.points);
    assert.equal(shared(bottom, left), 0, `bottom and left bar are apart at ${t} ms`);
    assert.equal(shared(bottom, right), 0, `bottom and right bar are apart at ${t} ms`);
    assert.equal(shared(left, right), 0, `the side bars are apart at ${t} ms`);
    const top = Math.min(...pts(bottom).map((p) => p.y));
    assert.ok(Math.max(...pts(left).map((p) => p.y)) < top && Math.max(...pts(right).map((p) => p.y)) < top, `side bars end above the base at ${t} ms`);
  }
});

test("the bars around a triangle are apart from each other and have the requested thickness", () => {
  const inner = { a: { x: 50, y: 0 }, l: { x: 20, y: 52 }, r: { x: 80, y: 52 } };
  const { base, left, right } = barPolygons(inner, 3, 2);
  const str = (p: Pt[]) => p.map((q) => `${q.x.toFixed(2)},${q.y.toFixed(2)}`).join(" ");
  assert.ok(shared(str(base), str(left)) === 0 && shared(str(base), str(right)) === 0 && shared(str(left), str(right)) === 0, "no two bars share a corner");
  // the base bar is 2 thick (measured straight down from its top edge at the middle) and a trapezoid wider at the bottom
  const [l, r, rb, lb] = base;
  assert.ok(Math.abs(lb.y - (inner.l.y + 2)) < 1e-6 && Math.abs(rb.y - (inner.r.y + 2)) < 1e-6);
  assert.ok(rb.x - lb.x > r.x - l.x, "wider at the bottom, cut along the slanted bars' inner edges");
  // the slanted bar is 3 thick: its outer top corner lies 3 away from its own inner line, and the apex stays open
  const topOuter = left[left.length - 1];
  const distToLine = (p: Pt, a: Pt, b: Pt) => Math.abs((b.x - a.x) * (a.y - p.y) - (a.x - p.x) * (b.y - a.y)) / Math.hypot(b.x - a.x, b.y - a.y);
  assert.ok(Math.abs(distToLine(topOuter, inner.a, inner.l) - 3) < 1e-6);
  assert.ok(left[0].x < inner.a.x && right[0].x > inner.a.x, "a gap between the two slanted bars at the apex");
});

test("the triangle contracts onto the target and its bars thin out", () => {
  let last = Infinity;
  for (let t = T.CONTRACT_START; t <= T.CONTRACT_END; t += 50) {
    const f = frame(t);
    const w = bbox(f.bars.map((b) => b.points)).w;
    assert.ok(w <= last + 0.01, `width never grows while contracting (${w} at ${t})`);
    last = w;
  }
  // thickness follows the film (share of the picture width): 31 at the start, 8 a fifth in, 5 at 45%, 3 at 64%, 0.9 at the end
  const at = (p: number) => frame(T.CONTRACT_START + p * (T.CONTRACT_END - T.CONTRACT_START)).thickness;
  assert.ok(Math.abs(at(0) - 32.1) < 1, `very thick slabs at first (${at(0).toFixed(1)})`);
  assert.ok(Math.abs(at(0.27) - 8) < 1.5 && Math.abs(at(0.45) - 5.3) < 1 && Math.abs(at(0.64) - 3) < 0.7, "and the film's thinning curve");
  assert.ok(at(0.64) > 2, "still plainly visible bars shortly before the lock");
  assert.ok(Math.abs(at(1) - 0.9) < 0.01, "the lock outline stays clearly visible");
  // the contraction is fast at first: about half way in after a fifth of the time (film: 98% -> 65% of a 98% -> 32% move)
  const widthAt = (p: number) => bbox(frame(T.CONTRACT_START + p * (T.CONTRACT_END - T.CONTRACT_START)).bars.map((b) => b.points)).w;
  const moved = (widthAt(0) - widthAt(0.27)) / (widthAt(0) - widthAt(1));
  assert.ok(moved > 0.45 && moved < 0.75, `already ${Math.round(moved * 100)}% of the way after 27% of the time`);
  const done = frame(T.CONTRACT_END);
  const box = bbox(done.bars.map((b) => b.points));
  assert.ok(Math.abs(box.cx - target.x) < 1, "centred on the target");
  assert.ok(box.w < 35 && box.w > 20, `about a third of the picture wide (${box.w})`);
  assert.ok(done.thickness < 1.5, "a thin outline");
  const { end } = triangleCorners(target, H);
  assert.ok(end.a.y < target.y && end.l.y > target.y, "apex above, base below the target");
});

test("the outline turns pale cyan and blinks, then settles", () => {
  assert.equal(frame(T.CYAN_START - 10).cyan, 0);
  assert.equal(frame(T.CYAN_END + 10).cyan, 1);
  const seen = new Set<number>();
  for (let t = T.BLINK_START; t < T.BLINK_END; t += 25) seen.add(frame(t).triangleOpacity);
  assert.ok(seen.has(1) && seen.has(0.25), "bright and dim while locking");
  assert.ok(Math.abs(frame(RUN_MS).triangleOpacity - 0.45) < 0.001, "then a faint outline stays");
});

test("three beams run from the bottom-left corner to three dots on the target", () => {
  assert.equal(frame(T.BEAMS_START - 1).beamsOpacity, 0);
  const f = frame(T.BEAMS_FULL);
  assert.ok(Math.abs(f.beamsOpacity - 0.5) < 0.001 && f.dotsOpacity === 1);
  assert.equal(f.beams.length, 3);
  for (const beam of f.beams) {
    const v = pts(beam);
    assert.ok(v[0].x < 5 && v[0].y > H * 0.7, "starts in the bottom-left");
    const end = v[v.length - 1];
    assert.ok(Math.hypot(end.x - target.x, end.y - target.y) < 2, "ends on the target");
  }
  assert.equal(f.dots.length, 3);
  for (const d of f.dots) assert.ok(Math.hypot(d.x - target.x, d.y - target.y) < 1.2, "a tight triangle on the target");
  assert.deepEqual(dotPositions(target), f.dots);
});

test("after the run the picture only follows the target", () => {
  assert.deepEqual(frameAt(RUN_MS + 5000, target, H), frameAt(RUN_MS + 20000, target, H));
  const moved = frameAt(RUN_MS + 5000, { x: 30, y: 20 }, H);
  assert.ok(Math.abs(moved.dots[0].x - 30) < 1.2 && Math.abs(moved.dots[0].y - 19) < 1.2, "the dots follow a moved target");
});

test("colours mix between red and cyan", () => {
  assert.equal(mixColor([0, 0, 0], [100, 200, 50], 0), "rgb(0,0,0)");
  assert.equal(mixColor([0, 0, 0], [100, 200, 50], 1), "rgb(100,200,50)");
  assert.equal(mixColor([0, 0, 0], [100, 200, 50], 0.5), "rgb(50,100,25)");
});
