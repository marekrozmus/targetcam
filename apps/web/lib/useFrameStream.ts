"use client";

import { useEffect, useRef, useState } from "react";
export type ConnState = "connecting" | "open" | "closed";

const MIN_DELAY = 500;
const MAX_DELAY = 5000;

/**
 * Connects to a frame WebSocket and reconnects with backoff.
 * Protocol (thermal and robocop): per frame one JSON text message (the meta), then one binary JPEG.
 * `onFrame` is called imperatively for every decoded frame (draw on a canvas);
 * the returned `meta` state is only for React overlays.
 */
export function useFrameStream<M>(url: string, onFrame: (bmp: ImageBitmap, meta: M) => void) {
  const [conn, setConn] = useState<ConnState>("connecting");
  const [meta, setMeta] = useState<M | null>(null);
  const onFrameRef = useRef(onFrame);

  useEffect(() => {
    onFrameRef.current = onFrame;
  }, [onFrame]);

  useEffect(() => {
    let ws: WebSocket | null = null;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let attempt = 0;
    let disposed = false;

    const connect = () => {
      if (disposed) return;
      setConn("connecting");
      ws = new WebSocket(url);
      let pending: M | null = null;
      let decoding = false;

      ws.onopen = () => {
        attempt = 0;
        setConn("open");
      };
      ws.onmessage = (ev) => {
        if (typeof ev.data === "string") {
          pending = JSON.parse(ev.data) as M;
          return;
        }
        const m = pending;
        pending = null;
        if (!m || decoding) return; // drop frame if the previous one is still decoding
        decoding = true;
        createImageBitmap(ev.data as Blob)
          .then((bmp) => {
            if (disposed) return bmp.close();
            onFrameRef.current(bmp, m);
            setMeta(m);
          })
          .catch(() => {})
          .finally(() => {
            decoding = false;
          });
      };
      ws.onclose = () => {
        if (disposed) return;
        setConn("closed");
        const delay = Math.min(MIN_DELAY * 2 ** attempt, MAX_DELAY);
        attempt += 1;
        timer = setTimeout(connect, delay);
      };
      ws.onerror = () => ws?.close();
    };

    connect();
    return () => {
      disposed = true;
      clearTimeout(timer);
      ws?.close();
    };
  }, [url]);

  return { conn, meta };
}
