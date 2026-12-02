"use client";

import type { ConnState } from "@/lib/useThermalStream";
import { fromC } from "@/lib/units";
import type { CameraStatus, FrameMeta, Unit } from "@/lib/types";

interface Props {
  conn: ConnState;
  camera: CameraStatus | null; // null: backend unreachable
  meta: FrameMeta | null;
  unit: Unit;
  /** Show the temperature range at the right (hidden together with the other temperature readings). */
  showRange?: boolean;
}

function cameraLabel(camera: CameraStatus | null): { text: string; ok: boolean } {
  if (!camera) return { text: "backend offline", ok: false };
  switch (camera.state) {
    case "streaming":
      return { text: `camera #${camera.camera_index} streaming`, ok: true };
    case "connecting":
      return { text: "looking for camera…", ok: false };
    case "disconnected":
      return { text: `camera disconnected${camera.error ? `: ${camera.error}` : ""}`, ok: false };
    default:
      return { text: "stopped", ok: false };
  }
}

export default function StatusBar({ conn, camera, meta, unit, showRange = true }: Props) {
  const cam = cameraLabel(camera);
  return (
    <footer className="statusbar">
      <span className={`dot ${conn === "open" ? "ok" : "bad"}`} />
      <span>stream: {conn}</span>
      <span className={`dot ${cam.ok ? "ok" : "bad"}`} />
      <span>{cam.text}</span>
      <span className="spacer" />
      {meta && (
        <span>
          {meta.width}×{meta.height} · {meta.fps.toFixed(1)} fps
          {showRange && ` · range ${fromC(meta.vmin, unit).toFixed(1)}–${fromC(meta.vmax, unit).toFixed(1)} °${unit}`}
        </span>
      )}
    </footer>
  );
}
