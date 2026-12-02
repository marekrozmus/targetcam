import assert from "node:assert/strict";
import { test } from "node:test";
import { RED_STOPS, bounds, crossings, hudData, label4, meshKind, meshPaths, outlineMesh, pad, redAt, redTable, type Pt } from "./terminator.ts";
import type { ScanResult } from "./types.ts";

test("the red mapping matches the colours measured in the reference frames", () => {
  // measured mid tones: (150, 30, 23) at 0.585, (225, 65, 55) at 0.88
  assert.ok(Math.abs(redAt(0.585, 0) * 255 - 150) < 2);
  assert.ok(Math.abs(redAt(0.585, 1) * 255 - 30) < 2);
  assert.ok(Math.abs(redAt(0.88, 2) * 255 - 55) < 2);
  assert.ok(redAt(0, 0) < 0.05 && redAt(0, 1) < 0.02, "shadows are black");
  assert.ok(redAt(1, 0) > 0.95 && redAt(1, 1) > 0.7 && redAt(1, 2) > 0.7, "the very brightest parts are pale");
  assert.ok(redAt(0.97, 1) < 0.5, "but bright areas below that stay red-orange (G about 100 of 255)");
  // deep red, not orange or brown: G and B stay far below R in the mid tones
  for (const t of [0.3, 0.5, 0.7]) assert.ok(redAt(t, 1) < redAt(t, 0) * 0.3 && redAt(t, 2) < redAt(t, 0) * 0.3);
});

test("every channel only gets brighter as the input gets brighter", () => {
  for (const ch of [0, 1, 2] as const) {
    const v = redTable(ch, 33).split(" ").map(Number);
    assert.equal(v.length, 33);
    for (let i = 1; i < v.length; i++) assert.ok(v[i] >= v[i - 1], `channel ${ch} at ${i}`);
  }
  assert.equal(RED_STOPS[0][0], 0);
  assert.equal(RED_STOPS[RED_STOPS.length - 1][0], 1);
});

test("meshes stay inside the 0..100 box and faces get the globe", () => {
  assert.equal(meshKind("face"), "globe");
  assert.equal(meshKind("Eye"), "globe");
  assert.equal(meshKind("cup"), "lattice");
  for (const kind of ["globe", "lattice"] as const) {
    const paths = meshPaths(kind);
    assert.ok(paths.length >= 10, kind);
    for (const d of paths) {
      assert.match(d, /^M /);
      for (const n of d.match(/-?\d+\.\d/g) ?? []) assert.ok(Number(n) >= -0.1 && Number(n) <= 100.1, `${kind}: ${n}`);
    }
  }
  assert.equal(meshPaths("lattice").length, 18); // 9 vertical + 9 horizontal lines
});

const result: ScanResult = {
  width: 450,
  height: 266,
  ts: 1764366127.456,
  words: ["face", "cup"],
  note: null,
  items: [
    { label: "face", score: 0.94, x: 287, y: 115, w: 64, h: 81, outline: null },
    { label: "cup", score: 0.31, x: 10.4, y: 150, w: 30, h: 30, outline: null },
  ],
};

test("number formatting", () => {
  assert.equal(pad(7, 5), "00007");
  assert.equal(pad(123456789, 5), "56789"); // keeps the last digits
  assert.equal(pad(-3, 2), "00");
  assert.equal(label4("face"), "FACE");
  assert.equal(label4("coffee mug"), "COFF");
  assert.equal(label4("a"), "A");
});

test("hud data uses the real scan values in the film's number format", () => {
  const d = hudData(result);
  assert.equal(d.count, 2);
  assert.equal(d.word, "FACE");
  assert.match(d.scanMode, /^\d{5}$/);
  assert.match(d.priority, /^\d{7}D$/);
  assert.match(d.checksum, /^\d{6}$/);
  assert.deepEqual(d.rows, ["FACE 00287 00115 94", "CUP  00010 00150 31"]);
  assert.equal(d.height, 81);
  assert.ok(d.pairs && d.pairs.flat().every((s) => /^\d{6}$/.test(s)));
  assert.deepEqual(hudData(result), d, "the same scan always shows the same numbers");
  const empty = hudData({ ...result, items: [], words: [] });
  assert.equal(empty.count, 0);
  assert.equal(empty.pairs, null);
  assert.deepEqual(empty.rows, []);
  assert.equal(empty.word, "");
});

const nums = (d: string) => (d.match(/-?\d+\.\d/g) ?? []).map(Number);

test("crossings of a polygon with a line", () => {
  const square: Pt[] = [[0, 0], [100, 0], [100, 100], [0, 100]];
  assert.deepEqual(crossings(square, "y", 50), [0, 100]);
  assert.deepEqual(crossings(square, "x", 25), [0, 100]);
  assert.deepEqual(crossings(square, "y", 150), []);
  const u: Pt[] = [[0, 0], [30, 0], [30, 70], [70, 70], [70, 0], [100, 0], [100, 100], [0, 100]]; // a U: gap at the top middle
  assert.deepEqual(crossings(u, "y", 30), [0, 30, 70, 100], "two separate stretches above the bottom of the U");
  assert.deepEqual(crossings(u, "y", 85), [0, 100]);
  assert.deepEqual(bounds(u), { x: 0, y: 0, w: 100, h: 100 });
});

test("the mesh wraps the outline and not its bounding rectangle", () => {
  // a thin tilted bar: its bounding box is much bigger than the bar
  const bar: Pt[] = [[10, 40], [20, 36], [110, 76], [100, 80]];
  const { box, paths } = outlineMesh(bar);
  assert.deepEqual(box, { x: 10, y: 36, w: 100, h: 44 });
  assert.match(paths[0], /^M .* Z$/, "the outline is the first path, closed");
  assert.ok(paths.length > 8);
  for (const d of paths) for (const v of nums(d)) assert.ok(v >= -1 && v <= 112, `${v} in ${d}`);
  const rows = paths.slice(1).filter((d) => /^M [\d.]+ [\d.]+ Q/.test(d));
  assert.ok(rows.length >= 4);
  // a bounding-rectangle mesh would have rows spanning x 0..100 everywhere; here each row is only a short stretch
  for (const d of rows) {
    const n = nums(d);
    assert.ok(n[n.length - 2] - n[0] < 60, `row too long for a thin bar: ${d}`);
  }
});

test("a concave shape gets two stretches on rows that cross the gap", () => {
  const u: Pt[] = [[0, 0], [30, 0], [30, 70], [70, 70], [70, 0], [100, 0], [100, 100], [0, 100]];
  const { paths } = outlineMesh(u, 10, 4);
  const rowsAt = (v: string) => paths.filter((d) => d.includes(` ${v} Q`));
  assert.equal(rowsAt("30.0").length, 2, "row at y=30 crosses both arms of the U");
  assert.equal(rowsAt("80.0").length, 1, "row at y=80 is below the gap: one stretch");
});

test("a degenerate outline gives no mesh instead of an error", () => {
  assert.deepEqual(outlineMesh([[5, 5], [10, 10]]).paths, []);
  assert.deepEqual(outlineMesh([[5, 5], [5, 5], [5, 5]]).paths, []);
  assert.deepEqual(outlineMesh([]).paths, []);
});
