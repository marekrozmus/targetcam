import assert from "node:assert/strict";
import { test } from "node:test";
import { MAX_GAP_MS, MIN_GAP_MS, burstLevel, nextGapMs, planBurst } from "./glitch.ts";

test("a burst has a few bands inside the picture and lasts a fraction of a second", () => {
  for (let i = 0; i < 200; i++) {
    const b = planBurst(Math.random);
    assert.ok(b.durationMs >= 100 && b.durationMs <= 400);
    assert.ok(b.slices.length >= 2 && b.slices.length <= 5);
    for (const s of b.slices) {
      assert.ok(s.y >= 0 && s.y + s.h <= 1 + 1e-9 && s.h > 0);
      assert.ok(Math.abs(s.dx) > 0 && Math.abs(s.dx) < 0.2);
    }
    assert.ok(b.lines.every((l) => l >= 0 && l <= 1));
  }
});

test("bursts are rare: seconds apart", () => {
  for (let i = 0; i < 100; i++) {
    const g = nextGapMs(Math.random);
    assert.ok(g >= MIN_GAP_MS && g <= MAX_GAP_MS);
  }
});

test("a burst builds up and dies away, and is off outside its time", () => {
  assert.equal(burstLevel(0, 0), 0);
  assert.equal(burstLevel(1, 0), 0);
  assert.ok(burstLevel(0.5, 0) > 0.9);
  assert.ok(burstLevel(0.5, 1) < burstLevel(0.5, 0), "flickers between frames");
});
