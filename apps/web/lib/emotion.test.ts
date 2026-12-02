import assert from "node:assert/strict";
import { test } from "node:test";
import { EMOTIONS, VERDICTS, topEmotions, verdictFor, type EmotionReading } from "./emotion.ts";

const reading = (best: (typeof EMOTIONS)[number]): EmotionReading => {
  const scores = Object.fromEntries(EMOTIONS.map((e) => [e, e === best ? 0.7 : 0.3 / 7])) as EmotionReading["scores"];
  return { label: best, score: 0.7, scores };
};

test("every expression has a verdict", () => {
  for (const e of EMOTIONS) assert.ok(VERDICTS[e].length > 10, e);
  assert.equal(Object.keys(VERDICTS).length, EMOTIONS.length);
  assert.match(verdictFor("surprised"), /salary/);
});

test("topEmotions returns the most likely ones, best first", () => {
  const top = topEmotions(reading("happy"), 3);
  assert.equal(top.length, 3);
  assert.equal(top[0].label, "happy");
  assert.ok(top[0].score > top[1].score);
  assert.equal(topEmotions(reading("sad"))[0].label, "sad");
  assert.equal(topEmotions(reading("sad")).length, 4);
});
