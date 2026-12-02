"use client";

import { WS_URL } from "./api";
import { useFrameStream, type ConnState } from "./useFrameStream";
import type { FrameMeta } from "./types";

export type { ConnState };

/** Thermal stream: /ws/stream. */
export function useThermalStream(onFrame: (bmp: ImageBitmap, meta: FrameMeta) => void) {
  return useFrameStream<FrameMeta>(WS_URL, onFrame);
}
