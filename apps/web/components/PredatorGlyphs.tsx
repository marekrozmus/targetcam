"use client";

import { useEffect, useState } from "react";
import { GLYPH_H, GLYPH_W, glyphPath, glyphRow, stepRow } from "@/lib/glyphs";

const COLS = 26;
const STEP_MS = 140;

/** Two rows of made-up alien glyphs along the bottom edge that keep changing, like the film's HUD script. */
export default function PredatorGlyphs() {
  const [rows, setRows] = useState<number[][]>(() => [glyphRow(COLS, 1), glyphRow(COLS, 2)]);
  const [reduceMotion, setReduceMotion] = useState(false);
  useEffect(() => {
    setReduceMotion(window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  }, []);
  useEffect(() => {
    if (reduceMotion) return;
    let n = 100;
    const id = setInterval(() => {
      n += 1;
      setRows((r) => [stepRow(r[0], n * 2), stepRow(r[1], n * 2 + 1)]);
    }, STEP_MS);
    return () => clearInterval(id);
  }, [reduceMotion]);

  const cell = GLYPH_W + 2;
  const width = COLS * cell;
  const rowH = GLYPH_H + 3;
  return (
    <svg className="pt-glyphs" viewBox={`0 0 ${width} ${rowH * 2}`} preserveAspectRatio="xMinYMax meet" aria-hidden="true">
      {rows.map((row, ri) => (
        <g key={ri} transform={`translate(0 ${ri * rowH + 1})`} opacity={ri === 0 ? 0.85 : 0.5}>
          {row.map((seed, i) => (
            <path key={i} d={glyphPath(seed)} transform={`translate(${i * cell + 1} 0)`} />
          ))}
        </g>
      ))}
    </svg>
  );
}
