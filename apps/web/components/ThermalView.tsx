"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import PredatorGlitch from "./PredatorGlitch";
import PredatorGlyphs from "./PredatorGlyphs";
import PredatorTargeting from "./PredatorTargeting";
import ViewHud from "./ViewHud";
import { useTemps, type TempGrid } from "@/lib/useTemps";
import { useThermalStream, type ConnState } from "@/lib/useThermalStream";
import { formatTemp } from "@/lib/units";
import type { FrameMeta, Unit } from "@/lib/types";

const MAX_SPOTS = 8;

interface Props {
  paused: boolean;
  unit: Unit;
  /** Spots are cleared when this changes (mirror/rotate move the pixels). */
  resetKey: string;
  /** Show the temperature readings (min / max / centre markers, hover readout, pinned spots). The film shows none. */
  showTemps: boolean;
  /** The Predator's targeting on the hottest point (the run is driven by `useTargeting` in PredatorMode). */
  targeting: { enabled: boolean; startedAt: number | null; target: { x: number; y: number } | null };
  /** Changing alien glyphs along the bottom edge. */
  glyphs: boolean;
  /** Now and then the picture tears for a moment, like an unstable video feed. */
  glitches: boolean;
  aim: "hottest" | "coldest";
  /** Set while the backend is up but the camera is not delivering frames. */
  cameraProblem?: string | null;
  onConnChange?: (c: ConnState) => void;
  onMeta?: (m: FrameMeta) => void;
}

interface Pt {
  x: number;
  y: number;
}

function Marker({ meta, xy, label, className }: {
  meta: FrameMeta;
  xy: [number, number];
  label: string;
  className: string;
}) {
  const left = ((xy[0] + 0.5) / meta.width) * 100;
  const top = ((xy[1] + 0.5) / meta.height) * 100;
  return (
    <div className={`marker ${className}`} style={{ left: `${left}%`, top: `${top}%` }}>
      <span className="marker-label">{label}</span>
    </div>
  );
}

function valueAt(grid: TempGrid | null, p: Pt): number | null {
  if (!grid || p.x < 0 || p.y < 0 || p.x >= grid.width || p.y >= grid.height) return null;
  return grid.data[p.y * grid.width + p.x];
}

/** Live thermal image with min/max/center overlays, hover readout and clickable spots. */
export default function ThermalView({ paused, unit, resetKey, showTemps, targeting, glyphs, glitches, aim, cameraProblem, onConnChange, onMeta }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const viewRef = useRef<HTMLDivElement>(null);
  const pausedRef = useRef(paused);
  const [shown, setShown] = useState<FrameMeta | null>(null);
  const [hover, setHover] = useState<Pt | null>(null);
  const [spots, setSpots] = useState<Pt[]>([]);

  const grid = useTemps(showTemps && (hover !== null || spots.length > 0) && !paused);

  useEffect(() => {
    pausedRef.current = paused;
  }, [paused]);

  useEffect(() => {
    setSpots([]);
  }, [resetKey]);

  const onFrame = useCallback((bmp: ImageBitmap) => {
    const canvas = canvasRef.current;
    if (canvas && !pausedRef.current) {
      if (canvas.width !== bmp.width || canvas.height !== bmp.height) {
        canvas.width = bmp.width;
        canvas.height = bmp.height;
      }
      canvas.getContext("2d")?.drawImage(bmp, 0, 0);
    }
    bmp.close();
  }, []);

  const { conn, meta } = useThermalStream(onFrame);

  // While paused keep the last meta so overlays stay in sync with the frozen image.
  useEffect(() => {
    if (!paused && meta) setShown(meta);
  }, [meta, paused]);

  useEffect(() => {
    onConnChange?.(conn);
  }, [conn, onConnChange]);

  useEffect(() => {
    if (shown) onMeta?.(shown);
  }, [shown, onMeta]);

  // Spots from before a resolution change are meaningless.
  useEffect(() => {
    if (shown) setSpots((s) => s.filter((p) => p.x < shown.width && p.y < shown.height));
  }, [shown?.width, shown?.height]); // eslint-disable-line react-hooks/exhaustive-deps

  const toPixel = (e: React.MouseEvent): Pt | null => {
    const rect = viewRef.current?.getBoundingClientRect();
    if (!rect || !shown) return null;
    const x = Math.floor(((e.clientX - rect.left) / rect.width) * shown.width);
    const y = Math.floor(((e.clientY - rect.top) / rect.height) * shown.height);
    if (x < 0 || y < 0 || x >= shown.width || y >= shown.height) return null;
    return { x, y };
  };

  const onClick = (e: React.MouseEvent) => {
    if (!showTemps) return; // no readings, nothing to pin
    const p = toPixel(e);
    if (!p) return;
    setSpots((s) => (s.length >= MAX_SPOTS ? s : [...s, p]));
  };

  const aspect = shown ? shown.width / shown.height : 4 / 3;
  const hoverValue = hover ? valueAt(grid, hover) : null;

  return (
    <div
      ref={viewRef}
      className="view corners predator-view"
      style={{ aspectRatio: String(aspect), cursor: showTemps ? undefined : "default" }}
      onMouseMove={(e) => setHover(showTemps ? toPixel(e) : null)}
      onMouseLeave={() => setHover(null)}
      onClick={onClick}
    >
      <canvas ref={canvasRef} className="thermal-canvas" width={256} height={192} />
      {glitches && <PredatorGlitch source={canvasRef} />}
      <ViewHud
        items={[
          "thermal",
          shown && `${shown.width}×${shown.height}`,
          shown && `${shown.fps.toFixed(0)} fps`,
          targeting.enabled && (targeting.startedAt !== null ? "target locked" : `searching ${aim === "coldest" ? "cold" : "heat"}`),
        ]}
      />
      {targeting.enabled && shown && <PredatorTargeting startedAt={targeting.startedAt} target={targeting.target} aspect={aspect} />}
      {glyphs && (
        <div className="pt-strip">
          <PredatorGlyphs />
        </div>
      )}
      {shown && showTemps && (
        <div className="overlay">
          <Marker meta={shown} xy={shown.max_xy} label={formatTemp(shown.max, unit)} className="max" />
          <Marker meta={shown} xy={shown.min_xy} label={formatTemp(shown.min, unit)} className="min" />
          <div className="marker center" style={{ left: "50%", top: "50%" }}>
            <span className="marker-label">{formatTemp(shown.center, unit)}</span>
          </div>
          {spots.map((p, i) => {
            const v = valueAt(grid, p);
            return (
              <div
                key={`${p.x}-${p.y}-${i}`}
                className="marker spot"
                title="Click to remove"
                style={{ left: `${((p.x + 0.5) / shown.width) * 100}%`, top: `${((p.y + 0.5) / shown.height) * 100}%` }}
                onClick={(e) => {
                  e.stopPropagation();
                  setSpots((s) => s.filter((_, j) => j !== i));
                }}
              >
                <span className="marker-label">{v === null ? "…" : formatTemp(v, unit)}</span>
              </div>
            );
          })}
          {hover && hoverValue !== null && (
            <div
              className="tooltip"
              style={{ left: `${((hover.x + 0.5) / shown.width) * 100}%`, top: `${((hover.y + 0.5) / shown.height) * 100}%` }}
            >
              {formatTemp(hoverValue, unit)}
            </div>
          )}
        </div>
      )}
      {showTemps && spots.length > 0 && (
        <button
          className="clear-spots"
          onClick={(e) => {
            e.stopPropagation();
            setSpots([]);
          }}
        >
          Clear spots ({spots.length})
        </button>
      )}
      {paused && <div className="badge">PAUSED</div>}
      {conn !== "open" ? (
        <div className="placeholder">
          {conn === "connecting" ? "Connecting to backend…" : "Backend unreachable, retrying…"}
        </div>
      ) : (
        cameraProblem && <div className="placeholder">{cameraProblem}</div>
      )}
    </div>
  );
}
