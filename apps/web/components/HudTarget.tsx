"use client";

import { useEffect, useRef } from "react";

const SMOOTH_MS = 110; // the face rectangle follows the detection with this time constant

interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
}

interface Props {
  width: number;
  height: number;
  /** The detected outline (a polygon from the segmentation), drawn as it comes, in real time. */
  shape: [number, number][] | null | undefined;
  /** The detection rectangle (a face), eased because it jitters from frame to frame. */
  box: Box;
}

/** The green outline of the tracked thing: its real shape if known, else the detection rectangle, which is eased. */
export default function HudTarget({ width, height, shape, box }: Props) {
  const ref = useRef<SVGRectElement>(null);
  const goal = useRef<Box>(box);
  goal.current = box;
  const hasShape = !!shape && shape.length >= 3;

  useEffect(() => {
    const el = ref.current;
    if (!el || hasShape) return;
    let cur = { ...goal.current };
    let last = performance.now();
    let raf = 0;
    const draw = () => {
      el.setAttribute("x", cur.x.toFixed(1));
      el.setAttribute("y", cur.y.toFixed(1));
      el.setAttribute("width", cur.w.toFixed(1));
      el.setAttribute("height", cur.h.toFixed(1));
    };
    const tick = (now: number) => {
      const k = 1 - Math.exp(-Math.min(now - last, 100) / SMOOTH_MS);
      last = now;
      const g = goal.current;
      cur = { x: cur.x + (g.x - cur.x) * k, y: cur.y + (g.y - cur.y) * k, w: cur.w + (g.w - cur.w) * k, h: cur.h + (g.h - cur.h) * k };
      draw();
      raf = requestAnimationFrame(tick);
    };
    draw();
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [hasShape]);

  return (
    <svg className="hud-target" viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none">
      {hasShape ? <polygon points={shape!.map(([px, py]) => `${px},${py}`).join(" ")} /> : <rect ref={ref} x={box.x} y={box.y} width={box.w} height={box.h} />}
    </svg>
  );
}
