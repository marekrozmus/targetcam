"use client";

import { useEffect, useState } from "react";

/** Types `text` out character by character after `delay` ms, so a line can be seen half written, as in the film. */
export default function Typed({ text, delay = 0, cps = 30 }: { text: string; delay?: number; cps?: number }) {
  const [shown, setShown] = useState(0);
  useEffect(() => {
    setShown(0);
    let timer: ReturnType<typeof setInterval> | undefined;
    const start = setTimeout(() => {
      let n = 0;
      timer = setInterval(() => {
        n += 1;
        setShown(n);
        if (n >= text.length && timer) clearInterval(timer);
      }, 1000 / cps);
    }, delay);
    return () => {
      clearTimeout(start);
      if (timer) clearInterval(timer);
    };
  }, [text, delay, cps]);
  return <>{text.slice(0, shown)}</>;
}
