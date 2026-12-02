"use client";

import { useEffect, useState } from "react";

/** Wall clock for the header. Empty until mounted, so server and browser never disagree about the time. */
export default function Clock() {
  const [now, setNow] = useState<Date | null>(null);
  useEffect(() => {
    setNow(new Date());
    const id = setInterval(() => setNow(new Date()), 1000);
    return () => clearInterval(id);
  }, []);
  if (!now) return <span className="clock" />;
  const pad = (n: number) => String(n).padStart(2, "0");
  return (
    <span className="clock">
      {now.getFullYear()}.{pad(now.getMonth() + 1)}.{pad(now.getDate())} · {pad(now.getHours())}:{pad(now.getMinutes())}:
      {pad(now.getSeconds())}
    </span>
  );
}
