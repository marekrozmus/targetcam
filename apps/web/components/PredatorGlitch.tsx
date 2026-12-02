"use client";

import { useEffect, useRef, type RefObject } from "react";
import { burstLevel, nextGapMs, planBurst } from "@/lib/glitch";

/**
 * Occasional signal glitches over the thermal picture: torn bands that slide sideways, thin interference lines and a
 * short drop-out. Draws a copy of the live picture, shifted, on a canvas over it; idle (and cleared) between bursts.
 */
export default function PredatorGlitch({ source }: { source: RefObject<HTMLCanvasElement | null> }) {
  const ref = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    let timer: ReturnType<typeof setTimeout>;
    let raf = 0;

    const clear = () => {
      const c = ref.current;
      c?.getContext("2d")?.clearRect(0, 0, c.width, c.height);
    };

    const run = () => {
      const burst = planBurst(Math.random);
      const start = performance.now();
      let frame = 0;
      const draw = (now: number) => {
        const out = ref.current;
        const src = source.current;
        const t = (now - start) / burst.durationMs;
        if (!out || !src || t >= 1) {
          clear();
          timer = setTimeout(run, nextGapMs(Math.random));
          return;
        }
        if (out.width !== src.width || out.height !== src.height) {
          out.width = src.width;
          out.height = src.height;
        }
        const ctx = out.getContext("2d")!;
        ctx.clearRect(0, 0, out.width, out.height);
        const level = burstLevel(t, frame++);
        for (const s of burst.slices) {
          const y = Math.round(s.y * out.height);
          const h = Math.max(1, Math.round(s.h * out.height));
          const dx = Math.round(s.dx * out.width * level);
          ctx.drawImage(src, 0, y, out.width, h, dx, y, out.width, h);
          // the band does not cover what it slid away from: a bright edge there
          ctx.fillStyle = `rgba(143, 239, 255, ${0.35 * level})`;
          ctx.fillRect(dx > 0 ? dx : out.width + dx - 1, y, 1, h);
        }
        ctx.fillStyle = `rgba(190, 240, 255, ${0.5 * level})`;
        for (const l of burst.lines) ctx.fillRect(0, Math.round(l * out.height), out.width, 1);
        if (burst.dropout && t > 0.4 && t < 0.55) {
          ctx.fillStyle = "rgba(0, 0, 0, 0.85)";
          ctx.fillRect(0, 0, out.width, out.height);
        }
        raf = requestAnimationFrame(draw);
      };
      raf = requestAnimationFrame(draw);
    };

    timer = setTimeout(run, 1200 + Math.random() * 1500);
    return () => {
      clearTimeout(timer);
      cancelAnimationFrame(raf);
      clear();
    };
  }, [source]);

  return <canvas ref={ref} className="thermal-canvas glitch-canvas" width={256} height={192} aria-hidden="true" />;
}
