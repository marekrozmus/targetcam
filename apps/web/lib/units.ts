import type { Unit } from "./types";

/** Convert an absolute temperature from °C. */
export function fromC(c: number, unit: Unit): number {
  return unit === "F" ? c * 1.8 + 32 : c;
}

export function formatTemp(c: number, unit: Unit): string {
  return `${fromC(c, unit).toFixed(1)}°${unit}`;
}
