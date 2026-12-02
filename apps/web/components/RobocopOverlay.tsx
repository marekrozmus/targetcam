"use client";

import EmotionPanel from "./EmotionPanel";
import HudTarget from "./HudTarget";
import type { RobocopMeta, RobocopStatus } from "@/lib/types";

export interface Drag {
  x0: number;
  y0: number;
  x1: number;
  y1: number; // all normalized 0..1
}

const signed = (v: number) => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(2)}`;

interface Props {
  meta: RobocopMeta;
  status: RobocopStatus | null;
  drag: Drag | null;
  locked: boolean;
  /** Where the targeting lines are (percent) and their animation phase (see lib/useAim.ts). */
  aim: { x: number; y: number };
  phase: string;
  verdict: boolean;
  showRaw: boolean;
}

/** Everything drawn over the Robocop picture: the target outline, crosshair lines, emotion panel, HUD text, banners. */
export default function RobocopOverlay({ meta, status, drag, locked, aim, phase, verdict, showRaw }: Props) {
  const target = meta.target ?? null;
  return (
    <div className="overlay">
      {/* Targeted element: green outline + translucent green fill (its real shape if known). */}
      {locked && target && (
        <HudTarget width={meta.width} height={meta.height} shape={target.shape} box={target} />
      )}
      {/* Film-style targeting: full-frame crosshair lines, only while a target is found. */}
      <div className={`hud-line hud-v ${phase}`} style={{ left: `${aim.x}%` }} />
      <div className={`hud-line hud-h ${phase}`} style={{ top: `${aim.y}%` }} />
      <div className={`hud-tick ${phase}`} style={{ left: `${aim.x}%`, top: `${aim.y}%` }} />
      {locked && target?.emotion && (
        <EmotionPanel
          reading={target.emotion}
          box={target}
          width={meta.width}
          height={meta.height}
          verdict={verdict}
          showRaw={showRaw}
        />
      )}
      <div className="hud-text">
        TARGETING<span className="hud-cursor">_</span>
        {locked && target && (
          <div className="hud-sub">
            X {signed(target.dx)} Y {signed(target.dy)}
          </div>
        )}
        {status?.emotion?.enabled && !target?.emotion && (
          <div className="hud-sub">{status.note ?? "waiting for a face…"}</div>
        )}
      </div>
      {meta.state === "lost" && (
        <div className="lost-banner">
          {status?.method === "color" ? "TARGET LOST · searching…" : "TARGET LOST · drag a new box"}
        </div>
      )}
      {meta.state === "no_target" && !drag && (
        <div className="hint-banner">
          {status?.note ??
            (status?.method === "ai"
              ? `Looking for “${status.prompt}”…`
              : "Drag a box around the pen to lock on")}
        </div>
      )}
      {drag && (
        <div
          className="drag-box"
          style={{
            left: `${Math.min(drag.x0, drag.x1) * 100}%`,
            top: `${Math.min(drag.y0, drag.y1) * 100}%`,
            width: `${Math.abs(drag.x1 - drag.x0) * 100}%`,
            height: `${Math.abs(drag.y1 - drag.y0) * 100}%`,
          }}
        />
      )}
    </div>
  );
}
