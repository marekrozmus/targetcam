import assert from "node:assert/strict";
import { test } from "node:test";
import { glyphPath, glyphRow, stepRow } from "./glyphs.ts";

test("a glyph is always the same for the same seed, and seeds differ", () => {
  assert.equal(glyphPath(5), glyphPath(5));
  const paths = new Set(Array.from({ length: 200 }, (_, i) => glyphPath(i)));
  assert.ok(paths.size > 100, "plenty of different glyphs");
});

test("glyph strokes stay inside the glyph box", () => {
  for (let i = 0; i < 300; i++) {
    const nums = (glyphPath(i).match(/-?\d+(\.\d+)?/g) ?? []).map(Number);
    assert.ok(nums.every((n) => n >= 0 && n <= 6), `glyph ${i}`);
  }
});

test("a step changes only a few glyphs of the row", () => {
  const row = glyphRow(26, 1);
  for (let k = 0; k < 50; k++) {
    const next = stepRow(row, k);
    assert.equal(next.length, row.length);
    const changed = next.filter((v, i) => v !== row[i]).length;
    assert.ok(changed >= 0 && changed <= 3);
  }
});
