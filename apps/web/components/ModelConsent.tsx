"use client";

import { useEffect, useRef, useState } from "react";
import { useModels } from "@/lib/useModels";

/**
 * Nothing is downloaded without asking. When a feature needs a model file that is not on disk, this window says what
 * it is, how big, where it comes from and where it will be saved, and waits for Download or Not now. A model that was
 * declined stays out of the way, with a small notice to change one's mind.
 */
export default function ModelConsent() {
  const { models, answer } = useModels();
  const [reviewing, setReviewing] = useState(false);
  const button = useRef<HTMLButtonElement>(null);

  const asking = models.filter((m) => m.state === "needed" || m.state === "downloading" || m.state === "error");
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
            {m.state === "downloading" && (
              <div className="consent-bar" role="progressbar" aria-label={`Downloading ${m.title}`}><i /></div>
            )}
            {m.state === "downloading" && <p className="hint">{m.downloaded_mb > 0 ? `${m.downloaded_mb.toFixed(1)} of ${m.size_mb} MB…` : "Connecting… (gives up after 30 s without data)"}</p>}
            {m.state === "error" && <p className="error">{m.error}</p>}
            {m.state !== "downloading" && (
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
