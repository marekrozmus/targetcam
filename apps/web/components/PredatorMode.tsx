"use client";

import { useEffect, useState } from "react";
import Controls from "./Controls";
import StatusBar from "./StatusBar";
import ThermalView from "./ThermalView";
import { useCameraStatus } from "@/lib/useCameraStatus";
import { useConfig } from "@/lib/useConfig";
import type { Aim } from "@/lib/targeting";
import { useTargeting } from "@/lib/useTargeting";
import type { ConnState } from "@/lib/useThermalStream";
import type { FrameMeta, Unit } from "@/lib/types";

const TEMPS_KEY = "targetcam.predator.temps";
const TARGETING_KEY = "targetcam.predator.targeting";
const GLYPHS_KEY = "targetcam.predator.glyphs";
const GLITCH_KEY = "targetcam.predator.glitches";
const AIM_KEY = "targetcam.predator.aim";

/** Predator mode: live thermal view, controls panel and status bar. */
export default function PredatorMode() {
  const [conn, setConn] = useState<ConnState>("connecting");
  const [meta, setMeta] = useState<FrameMeta | null>(null);
  const [paused, setPaused] = useState(false);
  const [unit, setUnit] = useState<Unit>("C");
  // The film shows no temperatures, so they can be switched off; both choices are remembered by the browser.
  const [showTemps, setShowTemps] = useState(true);
  const [targeting, setTargeting] = useState(true);
  const [glyphs, setGlyphs] = useState(true);
  const [glitches, setGlitches] = useState(false); // off by default: it is a look, not information
  const [aim, setAim] = useState<Aim>("hottest");
  useEffect(() => {
    setShowTemps(localStorage.getItem(TEMPS_KEY) !== "0");
    setTargeting(localStorage.getItem(TARGETING_KEY) !== "0");
    setGlyphs(localStorage.getItem(GLYPHS_KEY) !== "0");
    setGlitches(localStorage.getItem(GLITCH_KEY) === "1");
    setAim(localStorage.getItem(AIM_KEY) === "coldest" ? "coldest" : "hottest");
  }, []);
  const track = useTargeting(meta, targeting, aim);
  const camera = useCameraStatus();
  const { config, update, error } = useConfig();
  const cameraProblem =
    camera && camera.state !== "streaming"
      ? camera.state === "disconnected"
        ? "Camera not found or unplugged, retrying…"
        : "Looking for the camera…"
      : null;

  return (
    <>
      <main className="main">
        <ThermalView
          paused={paused}
          unit={unit}
          cameraProblem={cameraProblem}
          resetKey={config ? `${config.mirror}-${config.rotate}` : ""}
          showTemps={showTemps}
          glyphs={glyphs}
          glitches={glitches}
          aim={aim}
          targeting={{ enabled: targeting, startedAt: track.startedAt, target: track.target }}
          onConnChange={setConn} onMeta={setMeta} />
        <Controls
          config={config}
          update={update}
          error={error}
          meta={meta}
          paused={paused}
          onTogglePause={() => setPaused((p) => !p)}
          unit={unit}
          onUnit={setUnit}
          showTemps={showTemps}
          onShowTemps={(v) => {
            setShowTemps(v);
            localStorage.setItem(TEMPS_KEY, v ? "1" : "0");
          }}
          glyphs={glyphs}
          onGlyphs={(v) => {
            setGlyphs(v);
            localStorage.setItem(GLYPHS_KEY, v ? "1" : "0");
          }}
          glitches={glitches}
          onGlitches={(v) => {
            setGlitches(v);
            localStorage.setItem(GLITCH_KEY, v ? "1" : "0");
          }}
          aim={aim}
          onAim={(v) => {
            setAim(v);
            localStorage.setItem(AIM_KEY, v);
          }}
          targeting={targeting}
          onRetarget={track.retarget}
          canRetarget={track.canRetarget}
          onTargeting={(v) => {
            setTargeting(v);
            localStorage.setItem(TARGETING_KEY, v ? "1" : "0");
          }}
        />
      </main>
      <StatusBar conn={conn} camera={camera} meta={meta} unit={unit} showRange={showTemps} />
    </>
  );
}
