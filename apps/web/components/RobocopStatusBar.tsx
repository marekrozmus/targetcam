"use client";

import type { ConnState } from "@/lib/useThermalStream";
import type { RobocopMeta, RobocopStatus } from "@/lib/types";

interface Props {
  conn: ConnState;
  status: RobocopStatus | null;
  meta: RobocopMeta | null;
  streaming: boolean;
  locked: boolean;
  placeholder: string | null;
}

export default function RobocopStatusBar({ conn, status, meta, streaming, locked, placeholder }: Props) {
  return (
  <footer className="statusbar">
    <span className={`dot ${conn === "open" ? "ok" : "bad"}`} />
    <span>stream: {conn}</span>
    <span className={`dot ${streaming ? "ok" : "bad"}`} />
    <span>{streaming ? `camera ${status?.camera_index} streaming` : placeholder ?? "no camera"}</span>
    <span className={`dot ${locked ? "ok" : "bad"}`} />
    <span>{locked ? "target locked" : meta?.state === "lost" ? "target lost" : "no target"}</span>
    <span className="spacer" />
    {streaming && status && (
      <span>
        {status.method}
        {status.tracker ? ` · ${status.tracker}` : ""} · {status.fps.toFixed(0)} fps
      </span>
    )}
  </footer>
  );
}
