"use client";

import { useState } from "react";
import PredatorMode from "./PredatorMode";
import RobocopMode from "./RobocopMode";
import TerminatorMode from "./TerminatorMode";

type Mode = "predator" | "robocop" | "terminator";

const MODES: { id: Mode; label: string; hint: string }[] = [
  { id: "predator", label: "Predator", hint: "thermal camera" },
  { id: "robocop", label: "Robocop", hint: "visible-light targeting" },
  { id: "terminator", label: "Terminator", hint: "scan & select" },
];

/** App shell: mode switch. Only the active mode is mounted, so only its camera is open. */
export default function LiveView() {
  const [mode, setMode] = useState<Mode>("predator");

  return (
    <div className="shell" data-mode={mode}>
      <nav className="modes">
        {MODES.map((m) => (
          <button key={m.id} className={mode === m.id ? "on" : ""} onClick={() => setMode(m.id)}>
            {m.label} <small>{m.hint}</small>
          </button>
        ))}
      </nav>
      {mode === "predator" ? <PredatorMode /> : mode === "robocop" ? <RobocopMode /> : <TerminatorMode />}
    </div>
  );
}
