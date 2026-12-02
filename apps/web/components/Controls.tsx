"use client";

import { useState } from "react";
import type { Aim } from "@/lib/targeting";
import { API_URL } from "@/lib/api";
import { NumberField } from "./fields";
import { COLORMAPS, type Config, type FrameMeta, type Rotation, type Unit } from "@/lib/types";

interface Props {
  config: Config | null;
  update: (patch: Partial<Config>) => void;
  error: string | null;
  meta: FrameMeta | null;
  paused: boolean;
  onTogglePause: () => void;
  unit: Unit;
  onUnit: (u: Unit) => void;
  showTemps: boolean;
  onShowTemps: (v: boolean) => void;
  targeting: boolean;
  onTargeting: (v: boolean) => void;
  glyphs: boolean;
  onGlyphs: (v: boolean) => void;
  glitches: boolean;
  onGlitches: (v: boolean) => void;
  aim: Aim;
  onAim: (a: Aim) => void;
  /** Play the targeting animation again. */
  onRetarget: () => void;
  canRetarget: boolean;
}

export default function Controls({ config, update, error, meta, paused, onTogglePause, unit, onUnit, showTemps, onShowTemps, targeting, onTargeting, onRetarget, canRetarget, glyphs, onGlyphs, glitches, onGlitches, aim, onAim }: Props) {
  const [snapMsg, setSnapMsg] = useState<string | null>(null);

  const snapshot = async () => {
    setSnapMsg("saving…");
    try {
      const r = await fetch(`${API_URL}/api/snapshot`, { method: "POST" });
      if (!r.ok) throw new Error(`failed (${r.status})`);
      const j = (await r.json()) as { png: string };
      setSnapMsg(`saved ${j.png}`);
    } catch (e) {
      setSnapMsg(e instanceof Error ? e.message : "failed");
    }
  };

  const setManual = () =>
    update({
      range_mode: "manual",
      vmin: config?.vmin ?? Math.floor(meta?.vmin ?? 15),
      vmax: config?.vmax ?? Math.ceil(meta?.vmax ?? 40),
    });

  return (
    <aside className="controls">
      <section>
        <h3>View</h3>
        <div className="row">
          <button onClick={onTogglePause}>{paused ? "Resume" : "Pause"}</button>
          <button onClick={snapshot}>Snapshot</button>
        </div>
        {snapMsg && <p className="hint">{snapMsg}</p>}
        {config && (
          <label className="row">
            <input type="checkbox" checked={config.mirror} onChange={(e) => update({ mirror: e.target.checked })} />
            Mirror image
          </label>
        )}
        <label className="row">
          <input type="checkbox" checked={showTemps} onChange={(e) => onShowTemps(e.target.checked)} />
          Show temperatures
        </label>
        <div className="row">
          <label className="row">
            <input type="checkbox" checked={targeting} onChange={(e) => onTargeting(e.target.checked)} />
            Targeting
          </label>
          <button onClick={onRetarget} disabled={!targeting || !canRetarget} title="Play the targeting animation again">
            Retarget
          </button>
        </div>
        <label className="row">
          <input type="checkbox" checked={glyphs} onChange={(e) => onGlyphs(e.target.checked)} />
          Alien glyphs
        </label>
        <label className="row">
          <input type="checkbox" checked={glitches} onChange={(e) => onGlitches(e.target.checked)} />
          Signal glitches
        </label>
        <div className="row">
          <span>Aim at</span>
          <div className="seg">
            {(["hottest", "coldest"] as const).map((a) => (
              <button key={a} className={aim === a ? "on" : ""} onClick={() => onAim(a)}>
                {a}
              </button>
            ))}
          </div>
        </div>
        <div className="row">
          <span>Units</span>
          <div className="seg">
            {(["C", "F"] as const).map((u) => (
              <button key={u} className={unit === u ? "on" : ""} onClick={() => onUnit(u)}>
                °{u}
              </button>
            ))}
          </div>
        </div>
      </section>

      {!config ? (
        <p className="hint">Waiting for backend…</p>
      ) : (
        <>
          <section>
            <h3>Colormap</h3>
            <select value={config.colormap} onChange={(e) => update({ colormap: e.target.value as Config["colormap"] })}>
              {COLORMAPS.map((c) => (
                <option key={c} value={c}>{c}</option>
              ))}
            </select>
          </section>

          <section>
            <h3>Range</h3>
            <div className="seg">
              <button className={config.range_mode === "auto" ? "on" : ""} onClick={() => update({ range_mode: "auto" })}>
                Auto
              </button>
              <button className={config.range_mode === "manual" ? "on" : ""} onClick={setManual}>
                Manual
              </button>
            </div>
            {config.range_mode === "manual" && (
              <div className="row">
                <label>min °C <NumberField value={config.vmin ?? 0} onCommit={(v) => update({ vmin: v })} step={1} /></label>
                <label>max °C <NumberField value={config.vmax ?? 0} onCommit={(v) => update({ vmax: v })} step={1} /></label>
              </div>
            )}
          </section>

          <section>
            <h3>Image</h3>
            <label className="row">
              Rotate
              <select value={config.rotate} onChange={(e) => update({ rotate: Number(e.target.value) as Rotation })}>
                {[0, 90, 180, 270].map((r) => (
                  <option key={r} value={r}>{r}°</option>
                ))}
              </select>
            </label>
          </section>

          <section>
            <h3>Calibration</h3>
            <label className="row">
              Offset °C <NumberField value={config.offset} onCommit={(v) => update({ offset: v })} />
            </label>
            <p className="hint">Added to every temperature. Always in °C, also when units are °F.</p>
          </section>
        </>
      )}
      {error && <p className="error">{error}</p>}
    </aside>
  );
}
