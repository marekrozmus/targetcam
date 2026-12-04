"use client";

import { useEffect, useState } from "react";
import Typed from "./Typed";
import { hudData, label4, pad } from "@/lib/terminator";
import type { ScanResult } from "@/lib/types";

const digits = (n: number) => Array.from({ length: n }, () => Math.floor(Math.random() * 10)).join("");

/** Re-renders every `ms` while `active` (the numbers are random digits meanwhile). */
function useTick(active: boolean, ms: number) {
  const [, setTick] = useState(0);
  useEffect(() => {
    if (!active) return;
    const id = setInterval(() => setTick((t) => t + 1), ms);
    return () => clearInterval(id);
  }, [active, ms]);
}

/**
 * A few lines of screen text. While `live` (scanning) they are plain text that is re-rendered with new digits; afterwards
 * they are typed out. Every block must have its own key at the call site (see `slot`), because sibling blocks that share
 * a key make React keep stale copies in the DOM.
 */
function Block({ lines, live, step = 230 }: { lines: string[]; live: boolean; step?: number }) {
  // `once`: a scan that repeats changes the numbers every pass; they update in place, they are not typed out again
  return (
    <>
      {lines.map((t, i) => (
        <div key={i}>{live ? t : <Typed text={t} delay={i * step} once />}</div>
      ))}
    </>
  );
}

/** Small lattice with a blip per found item: the film's grid in the corner. */
function MiniMap({ result }: { result: ScanResult | null }) {
  return (
    <svg className="t-map" viewBox="0 0 90 80" aria-hidden="true">
      {Array.from({ length: 10 }, (_, i) => (
        <line key={`v${i}`} x1={i * 10} y1={0} x2={i * 10} y2={80} />
      ))}
      {Array.from({ length: 9 }, (_, i) => (
        <line key={`h${i}`} x1={0} y1={i * 10} x2={90} y2={i * 10} />
      ))}
      {result?.items.map((it, i) => {
        const x = ((it.x + it.w / 2) / result.width) * 90;
        const y = ((it.y + it.h / 2) / result.height) * 80;
        return <polygon key={i} className={i === 0 ? "blip primary" : "blip"} points={`${x},${y - 4} ${x + 3.5},${y + 3} ${x - 3.5},${y + 3}`} />;
      })}
    </svg>
  );
}

/**
 * The T-800's screen text, modelled on the film frames: CRITERIA with a count, DEGREE ABSOLUTE / CHECKSUM,
 * SCAN MODE / ACQUIRE / PRIORITY with a row of numbers per item, a lattice mini-map and two number pairs beside the
 * best item. While scanning the numbers race; afterwards the real values (positions, sizes, scores) are typed out.
 */
export default function TerminatorHud({ result, scanning, scanKey, word }: { result: ScanResult | null; scanning: boolean; scanKey: number; word: string }) {
  useTick(scanning, 90);
  const data = result ? hudData(result) : null;
  const w4 = label4(word.split(",")[0] ?? "") || "----";
  const first = result?.items[0];

  const count = scanning ? digits(3) : pad(data?.count ?? 0, 3);
  const scanMode = scanning ? digits(5) : (data?.scanMode ?? "00000");
  const priority = scanning ? `${digits(7)}D` : (data?.priority ?? "0000000D");
  const rows = scanning ? [0, 1, 2].map(() => `${w4.padEnd(4, " ")} ${digits(5)} ${digits(5)} ${digits(2)}`) : (data?.rows ?? []);
  const acquire = `ACQUIRE ${(word.split(",")[0] ?? "").trim().toUpperCase() || "TARGET"}`;
  const status = scanning ? "ALL MEASURE" : data ? (data.count ? "ALL MEASURED" : "NO MATCH") : "STANDBY";

  // `slot` makes the key unique among siblings; `scanKey` restarts the typing for the first result after nothing was shown
  const block = (slot: string, lines: string[]) => <Block key={`${slot}-${scanKey}-${scanning}`} lines={lines} live={scanning} />;

  // keep the text off the best item: when it is on the right half, the layout flips to the other side
  const swap = !scanning && !!first && !!result && (first.x + first.w / 2) / result.width > 0.55;

  // Nothing on screen until a scan runs, and nothing again after Clear
  if (!scanning && !result) return null;

  return (
    <div className={`t-hud${swap ? " t-swap" : ""}`}>
      <div className="t-block t-lt">
        <div>CRITERIA:</div>
        <div className="t-stars">{"*".repeat(10)}</div>
        {block("criteria", [`${count} ${w4}`, ...(data && first ? [`HGHT ${pad(data.height, 3)}`] : [])])}
      </div>

      {data && !scanning && (
        <div className="t-block t-lm">
          {block("degree", ["DEGREE ABSOLUTE", `CHECKSUM ${data.checksum}`, "EXTRAPOLATION", "LEVEL"])}
        </div>
      )}

      <div className="t-right">
        <MiniMap result={scanning ? null : result} />
        <div className="t-block">
          {block("mode", [`SCAN MODE ${scanMode}`, acquire, `PRIORITY ${priority}`])}
          <div className="t-gap" />
          {block("rows", rows)}
          <div className="t-gap" />
          {block("status", [status])}
        </div>
      </div>

      {data?.pairs && first && result && !scanning && (
        <>
          <div
            className="t-pair t-pair-left"
            style={{ right: `${100 - (first.x / result.width) * 100 + 1.4}%`, top: `${((first.y + first.h) / result.height) * 100 - 9}%` }}
          >
            <div>{data.pairs[0][0]}</div>
            <div>{data.pairs[0][1]}</div>
          </div>
          <div
            className="t-pair"
            style={{ left: `${((first.x + first.w) / result.width) * 100 + 1.4}%`, top: `${((first.y + first.h) / result.height) * 100 - 9}%` }}
          >
            <div>{data.pairs[1][0]}</div>
            <div>{data.pairs[1][1]}</div>
          </div>
        </>
      )}
    </div>
  );
}
