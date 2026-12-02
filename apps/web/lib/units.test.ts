import assert from "node:assert/strict";
import { test } from "node:test";
import { formatTemp, fromC } from "./units.ts";

test("fromC converts to Fahrenheit and leaves Celsius alone", () => {
  assert.equal(fromC(0, "F"), 32);
  assert.equal(fromC(100, "F"), 212);
  assert.equal(fromC(36.6, "C"), 36.6);
});

test("formatTemp rounds to one decimal and adds the unit", () => {
  assert.equal(formatTemp(36.64, "C"), "36.6°C");
  assert.equal(formatTemp(37, "F"), "98.6°F");
});
