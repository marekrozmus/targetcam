"use client";

import { useEffect, useState } from "react";
import { COLORS, RUN_MS, frameAt, mixColor, toUnits, type Pt } from "@/lib/targeting";

const rgb = (c: readonly number[]) => `rgb(${c.join(",")})`;

/**
 * The Predator's targeting over the picture (see lib/targeting.ts for the sequence): a red triangle builds up and
 * contracts onto the target, locks as a blinking cyan outline, and three red beams end in three pink dots.
 * `startedAt` is when the run began (performance.now()); the animation is redrawn every frame while it runs.
 */
export default function PredatorTargeting({ startedAt, target, aspect }: { startedAt: number | null; target: Pt | null; aspect: number }) {
  const [now, setNow] = useState(0);
  const [reduceMotion, setReduceMotion] = useState(false);
  useEffect(() => {
    setReduceMotion(window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  }, []);

  useEffect(() => {
    if (startedAt === null) return;
    let raf = 0;
    const tick = () => {
      const n = performance.now();
      setNow(n);
      if (n - startedAt < RUN_MS) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [startedAt]);

  if (startedAt === null || !target) return null;
  const t = reduceMotion ? RUN_MS : Math.min(RUN_MS, Math.max(0, now - startedAt)); // before the first frame: the empty start
  const height = 100 / aspect;
  const f = frameAt(t, toUnits(target, aspect), height);
  const blur = ((1 - f.cyan) * 0.5).toFixed(2); // the film's bars have crisp edges

  return (
    <svg className="pt-svg" viewBox={`0 0 100 ${height}`} preserveAspectRatio="none" aria-hidden="true">
      <g opacity={f.beamsOpacity} fill={rgb(COLORS.beam)} style={{ filter: "blur(0.8px)" }}>
        {f.beams.map((points, i) => (
          <polygon key={i} points={points} />
        ))}
      </g>
      <g
        opacity={f.triangleOpacity}
        fill={mixColor(COLORS.bar, COLORS.outline, f.cyan)}
        style={{ filter: `blur(${blur}px) drop-shadow(0 0 ${(f.cyan * 6).toFixed(1)}px rgba(143,239,255,0.95))` }}
      >
        {f.bars.map((b, i) => (
          <polygon key={i} points={b.points} opacity={b.opacity} />
        ))}
      </g>
      <g opacity={f.dotsOpacity} style={{ filter: "drop-shadow(0 0 3px rgba(255,58,122,0.95))" }}>
        {f.dots.map((d, i) => (
          <g key={i}>
            <circle cx={d.x} cy={d.y} r={0.55} fill={rgb(COLORS.dot)} stroke="#150005" strokeWidth={0.22} />
            <circle cx={d.x} cy={d.y} r={0.2} fill="#ffd7e4" />
          </g>
        ))}
      </g>
    </svg>
  );
}
