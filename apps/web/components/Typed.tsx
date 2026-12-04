"use client";

import { useEffect, useState } from "react";

/**
 * Types `text` out character by character after `delay` ms, so a line can be seen half written, as in the film.
 * With `once`, only the first text is typed; when the text changes later (new numbers) the new text appears at once.
 */
export default function Typed({ text, delay = 0, cps = 30, once = false }: { text: string; delay?: number; cps?: number; once?: boolean }) {
  const [shown, setShown] = useState(0);
  const [done, setDone] = useState(false);
  const settled = once && done; // the first text has been typed: later texts show at once
  useEffect(() => {
    if (settled) return;
    setShown(0);
    let timer: ReturnType<typeof setInterval> | undefined;
    const start = setTimeout(() => {
      let n = 0;
      timer = setInterval(() => {
        n += 1;
        setShown(n);
        if (n >= text.length && timer) {
          clearInterval(timer);
          setDone(true);
        }
      }, 1000 / cps);
    }, delay);
    return () => {
      clearTimeout(start);
      if (timer) clearInterval(timer);
    };
  }, [text, delay, cps, settled]);
  return <>{settled ? text : text.slice(0, shown)}</>;
}
