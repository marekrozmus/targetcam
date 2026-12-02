"use client";

import { useEffect, useState } from "react";

/** Number input that commits on blur or Enter (not on every keystroke). */
export function NumberField({ value, onCommit, step = 0.1 }: {
  value: number;
  onCommit: (v: number) => void;
  step?: number;
}) {
  const [text, setText] = useState(String(value));
  useEffect(() => setText(String(value)), [value]);
  const commit = () => {
    const v = parseFloat(text);
    if (Number.isFinite(v) && v !== value) onCommit(v);
    else setText(String(value));
  };
  return (
    <input
      type="number"
      step={step}
      value={text}
      onChange={(e) => setText(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => e.key === "Enter" && e.currentTarget.blur()}
    />
  );
}

/** Slider that sends its value when released (not while dragging). */
export function ScoreSlider({ value, onCommit, min = 0.02, max = 0.5, step = 0.01, label = "Minimum score" }: {
  value: number;
  onCommit: (v: number) => void;
  min?: number;
  max?: number;
  step?: number;
  label?: string;
}) {
  const [v, setV] = useState(value);
  useEffect(() => setV(value), [value]);
  const commit = () => v !== value && onCommit(v);
  return (
    <input
      type="range"
      min={min}
      max={max}
      step={step}
      value={v}
      onChange={(e) => setV(Number(e.target.value))}
      onPointerUp={commit}
      onKeyUp={commit}
      onBlur={commit}
      aria-label={label}
    />
  );
}

/** Text input that applies on Enter or the button (not on every keystroke). */
export function PromptField({ value, onApply }: { value: string; onApply: (v: string) => void }) {
  const [text, setText] = useState(value);
  useEffect(() => setText(value), [value]);
  const apply = () => {
    const v = text.trim();
    if (v && v !== value) onApply(v);
    else setText(value);
  };
  return (
    <div className="row">
      <input
        type="text"
        value={text}
        maxLength={100}
        placeholder="face, cup"
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => e.key === "Enter" && apply()}
        aria-label="What to look for"
      />
      <button onClick={apply}>Look</button>
    </div>
  );
}
