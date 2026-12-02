"use client";

import { useEffect, useRef, useState } from "react";
import { topEmotions, verdictFor, type EmotionReading } from "@/lib/emotion";

interface Props {
  reading: EmotionReading;
  /** The face box in image pixels, and the image size. */
  box: { x: number; y: number; w: number; h: number };
  width: number;
  height: number;
  verdict: boolean;
  showRaw?: boolean;
}

const SMOOTH_MS = 220; // time constant of the follow: the panel glides after the face instead of sticking to its box

/** Readout next to the tracked face: the expression, the top scores as bars and (optionally) a joke verdict. */
export default function EmotionPanel({ reading, box, width, height, verdict, showRaw = false }: Props) {
  const ref = useRef<HTMLDivElement>(null);
  // the face box in percent of the picture; the panel eases towards it
  const goal = useRef({ x0: 0, x1: 0, y: 0 });
  goal.current = { x0: (box.x / width) * 100, x1: ((box.x + box.w) / width) * 100, y: (box.y / height) * 100 };
  const [onRight, setOnRight] = useState(() => goal.current.x1 < 62);
  const onRightRef = useRef(onRight);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    let cur = { ...goal.current };
    let last = performance.now();
    let raf = 0;
    const apply = () => {
      // a little hysteresis, so the panel does not flip sides back and forth at the limit
      const right = onRightRef.current ? cur.x1 < 66 : cur.x1 < 58;
      if (right !== onRightRef.current) {
        onRightRef.current = right;
        setOnRight(right);
      }
      el.style.left = `${right ? cur.x1 + 1.5 : cur.x0 - 1.5}%`;
      el.style.top = `${cur.y}%`;
    };
    const tick = (now: number) => {
      const k = 1 - Math.exp(-Math.min(now - last, 100) / SMOOTH_MS);
      last = now;
      const g = goal.current;
      cur = { x0: cur.x0 + (g.x0 - cur.x0) * k, x1: cur.x1 + (g.x1 - cur.x1) * k, y: cur.y + (g.y - cur.y) * k };
      apply();
      raf = requestAnimationFrame(tick);
    };
    apply();
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, []);

  return (
    <div ref={ref} className="emo-panel" style={{ transform: onRight ? "none" : "translateX(-100%)" }}>
      <div className="emo-title">
        {reading.label} <span>{Math.round(reading.score * 100)}%</span>
        {reading.calibrated && <em>calibrated</em>}
      </div>
      {topEmotions(reading).map((e) => (
        <div key={e.label} className="emo-row">
          <span className="emo-name">{e.label}</span>
          <span className="emo-bar">
            <i style={{ width: `${Math.round(e.score * 100)}%` }} />
          </span>
        </div>
      ))}
      {showRaw && reading.raw && (
        <div className="emo-raw">
          model says:{" "}
          {topEmotions({ ...reading, scores: reading.raw }, 3)
            .map((e) => `${e.label} ${Math.round(e.score * 100)}`)
            .join(" · ")}
        </div>
      )}
      {verdict && <div className="emo-verdict">{verdictFor(reading.label)}</div>}
      <div className="emo-foot">for entertainment only</div>
    </div>
  );
}
