"use client";

import { useEffect, useRef, useState } from "react";
import type { ModelInfo } from "@/lib/types";
import { useModels } from "@/lib/useModels";

const DONE_MS = 2500;

/** A bar that fills as the file arrives, with the numbers; moving stripes only while nothing has arrived yet. */
function Progress({ m }: { m: ModelInfo }) {
  const started = m.downloaded_mb > 0;
  const pct = Math.min(100, Math.round((m.downloaded_mb / Math.max(m.total_mb, 0.1)) * 100));
  return (
    <>
      <div
        className={`consent-bar${started ? " filled" : ""}`}
        role="progressbar"
        aria-label={`Downloading ${m.title}`}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={started ? pct : undefined}
      >
        <i style={started ? { width: `${pct}%` } : undefined} />
      </div>
      <p className="hint">
        {started ? `${m.downloaded_mb.toFixed(1)} of ${m.total_mb} MB (${pct}%)` : "Connecting… (gives up after 30 s without data)"}
      </p>
    </>
  );
}

/**
 * Nothing is downloaded without asking. When a feature needs a model file that is not on disk, this window says what
 * it is, how big, where it comes from and where it will be saved, and waits for Download or Not now. A model that was
 * declined stays out of the way, with a small notice to change one's mind.
 */
export default function ModelConsent() {
  const { models, answer } = useModels();
  const [reviewing, setReviewing] = useState(false);
  const button = useRef<HTMLButtonElement>(null);

  // a model that has just finished stays in the window for a moment, so a quick download is seen to be done
  const [done, setDone] = useState<Set<string>>(new Set());
  const seen = useRef<Map<string, string>>(new Map());
  useEffect(() => {
    const finished: string[] = [];
    for (const m of models) {
      if (seen.current.get(m.key) === "downloading" && m.state === "present") finished.push(m.key);
      seen.current.set(m.key, m.state);
    }
    if (finished.length === 0) return;
    setDone((d) => new Set([...d, ...finished]));
    // no cleanup on purpose: the list is replaced at every poll, which must not cancel this timer
    setTimeout(() => setDone((d) => new Set([...d].filter((k) => !finished.includes(k)))), DONE_MS);
  }, [models]);

  const asking = models.filter((m) => m.state === "needed" || m.state === "downloading" || m.state === "error" || done.has(m.key));
  const declined = models.filter((m) => m.state === "declined");
  const shown = reviewing ? [...asking, ...declined] : asking;
  const open = shown.length > 0;

  useEffect(() => {
    if (declined.length === 0) setReviewing(false);
  }, [declined.length]);
  useEffect(() => {
    if (open) button.current?.focus();
  }, [open, shown.length]);

  if (!open) {
    return declined.length > 0 ? (
      <div className="consent-chip">
        Not downloaded: {declined.map((m) => m.title).join(", ")}
        <button onClick={() => setReviewing(true)}>Review…</button>
      </div>
    ) : null;
  }

  return (
    <div className="consent-backdrop" role="dialog" aria-modal="true" aria-labelledby="consent-title">
      <div className="consent">
        <h3 id="consent-title">Download needed</h3>
        <p className="hint">Targetcam never downloads anything without your OK. This feature needs:</p>
        {shown.map((m, i) => (
          <section key={m.key} className="consent-model">
            <b>{m.title}</b> <span>{m.size_mb} MB</span>
            <p>{m.purpose}.</p>
            <p className="hint">
              From <a href={m.url} target="_blank" rel="noopener noreferrer">{m.url.replace(/^https:\/\//, "")}</a>
              {" "}(<a href={m.source} target="_blank" rel="noopener noreferrer">project page and licence</a>).
              Saved once to <code>{m.folder}</code>.
            </p>
            {m.state === "downloading" && <Progress m={m} />}
            {done.has(m.key) && m.state === "present" && <p className="hint">✓ Downloaded. It is loaded the first time it is used, which can take a few seconds.</p>}
            {m.state === "error" && <p className="error">{m.error}</p>}
            {m.state !== "downloading" && m.state !== "present" && (
              <div className="row">
                <button ref={i === 0 ? button : undefined} onClick={() => answer(m.key, "download")}>
                  {m.state === "error" ? "Try again" : "Download"}
                </button>
                <button onClick={() => answer(m.key, "decline")}>Not now</button>
              </div>
            )}
          </section>
        ))}
        {reviewing && declined.length > 0 && asking.length === 0 && (
          <div className="row">
            <button onClick={() => setReviewing(false)}>Close</button>
          </div>
        )}
      </div>
    </div>
  );
}
