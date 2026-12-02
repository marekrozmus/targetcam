"use client";

import ModelConsent from "./ModelConsent";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import RedFilter from "./RedFilter";
import TerminatorHud from "./TerminatorHud";
import ViewHud from "./ViewHud";
import WireMesh from "./WireMesh";
import { API_URL, ROBOCOP_WS_URL } from "@/lib/api";
import { Interlacer } from "@/lib/interlace";
import type { RobocopMeta, ScanResult } from "@/lib/types";
import { useFrameStream } from "@/lib/useFrameStream";
import { useVisibleCamera } from "@/lib/useVisibleCamera";

const FILM_KEY = "targetcam.robocop.film";
const MIN_SWEEP_MS = 1500; // the scanning animation plays at least this long, even if the scan is quick
const pad = (n: number) => String(n).padStart(2, "0");

/**
 * Terminator mode: pick a camera, press Scan. The picture is searched ONCE and everything found is
 * marked on screen and stays marked (nothing is tracked). Rescan searches again.
 */
export default function TerminatorMode() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const cam = useVisibleCamera();
  const { status } = cam;

  const [film, setFilm] = useState(true);
  const filmRef = useRef(true);
  const interlacer = useMemo(() => new Interlacer(), []);
  useEffect(() => {
    filmRef.current = film;
  }, [film]);
  useEffect(() => {
    setFilm(localStorage.getItem(FILM_KEY) !== "0");
  }, []);

  const onFrame = useCallback(
    (bmp: ImageBitmap) => {
      const canvas = canvasRef.current;
      if (canvas) interlacer.draw(canvas, bmp, filmRef.current);
      bmp.close();
    },
    [interlacer],
  );
  const { conn, meta } = useFrameStream<RobocopMeta>(ROBOCOP_WS_URL, onFrame);

  // ---- the scan ----
  const [words, setWords] = useState("face");
  const [result, setResult] = useState<ScanResult | null>(null);
  const [scanning, setScanning] = useState(false);
  const [scanError, setScanError] = useState<string | null>(null);
  const [scanKey, setScanKey] = useState(0); // restarts the box animation on every scan

  const runScan = async () => {
    if (scanning) return;
    setScanning(true);
    setResult(null);
    setScanError(null);
    const started = Date.now();
    try {
      const r = await fetch(`${API_URL}/api/robocop/scan`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ words }),
      });
      const body = await r.json().catch(() => null);
      if (!r.ok) throw new Error(typeof body?.detail === "string" ? body.detail : `scan failed (${r.status})`);
      await new Promise((done) => setTimeout(done, Math.max(0, MIN_SWEEP_MS - (Date.now() - started))));
      setResult(body as ScanResult);
      setScanKey((k) => k + 1);
    } catch (e) {
      setScanError(e instanceof Error ? e.message : "scan failed");
    } finally {
      setScanning(false);
    }
  };

  // Marks belong to one picture: drop them when the camera, mirroring or picture size changes.
  const cameraIndex = status?.camera_index ?? null;
  const mirrored = status?.mirror ?? null;
  useEffect(() => {
    setResult(null);
  }, [cameraIndex, mirrored]);
  useEffect(() => {
    if (result && meta && (meta.width !== result.width || meta.height !== result.height)) setResult(null);
  }, [meta, result]);

  const streaming = status?.state === "streaming";
  const aspect = meta ? meta.width / meta.height : 4 / 3;
  const placeholder =
    conn !== "open"
      ? "Connecting to backend…"
      : !status || status.state === "stopped"
        ? "Choose a camera"
        : status.state === "connecting"
          ? "Opening camera…"
          : status.state === "disconnected"
            ? `Camera problem${status.error ? `: ${status.error}` : ""}`
            : null;

  const readout = scanning
    ? "SCANNING"
    : result
      ? result.items.length
        ? `${result.items.length} FOUND`
        : "NOTHING FOUND"
      : "READY";

  return (
    <>
      <RedFilter />
      <main className="main">
        <div className="view terminator-view corners" style={{ aspectRatio: String(aspect) }}>
          <canvas ref={canvasRef} className={`thermal-canvas${film ? " film" : ""}`} width={640} height={480} />
          {streaming && (
            <ViewHud
              items={[
                status?.camera_index != null ? `cam ${status.camera_index}` : null,
                meta && `${meta.width}×${meta.height}`,
                meta && `${meta.fps.toFixed(0)} fps`,
              ]}
            />
          )}
          {streaming && (
            <div className="overlay">
              {scanning && <div className="scan-sweep" />}
              {result?.items.map((it, i) => (
                <WireMesh key={`${scanKey}-${i}`} item={it} index={i} result={result} />
              ))}
              <TerminatorHud result={result} scanning={scanning} scanKey={scanKey} word={words} />
            </div>
          )}
          {film && <div className="crt" />}
          {placeholder && <div className="placeholder">{placeholder}</div>}
        </div>

        <aside className="controls">
          <section>
            <h3>Camera</h3>
            <select
              value={status && status.state !== "stopped" ? (status.camera_index ?? "") : ""}
              onChange={(e) => e.target.value !== "" && cam.select(Number(e.target.value))}
              disabled={cam.scanning}
            >
              <option value="">{cam.scanning ? "Scanning cameras (up to ~20 s)…" : "Choose a camera…"}</option>
              {cam.cameras?.map((c) => (
                <option key={c.index} value={c.index}>
                  Camera {c.index} ({c.width}×{c.height})
                </option>
              ))}
            </select>
            <div className="row">
              <button onClick={cam.scanCameras} disabled={cam.scanning}>Rescan cameras</button>
              <button onClick={cam.stop} disabled={!status || status.state === "stopped"}>Stop</button>
            </div>
            <label className="row">
              <input type="checkbox" checked={status?.mirror ?? false} disabled={!status} onChange={(e) => cam.setMirror(e.target.checked)} />
              Mirror image
            </label>
            <label className="row">
              <input
                type="checkbox"
                checked={film}
                onChange={(e) => {
                  setFilm(e.target.checked);
                  localStorage.setItem(FILM_KEY, e.target.checked ? "1" : "0");
                }}
              />
              Film look (scanlines, interlacing)
            </label>
          </section>

          <section>
            <h3>Scan</h3>
            <label className="row stack">
              Look for (words, comma separated)
              <input
                type="text"
                value={words}
                maxLength={100}
                placeholder="face"
                onChange={(e) => setWords(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && streaming && runScan()}
              />
            </label>
            <div className="row">
              <button className="primary" onClick={runScan} disabled={!streaming || scanning || !words.trim()}>
                {scanning ? "Scanning…" : result || scanError ? "Rescan" : "Scan"}
              </button>
              <button onClick={() => setResult(null)} disabled={!result}>Clear</button>
            </div>
            <p className="hint">
              The picture is searched once and what is found stays marked, even if it moves. Press Rescan to search
              again. Words: face, eye, head and a short list of everyday things (cup, phone, person, …), see the README. A pen is not detectable here.
            </p>
            {result?.note && <p className="hint">{result.note}</p>}
            {scanError && <p className="error">{scanError}</p>}
          </section>

          {result && (
            <section>
              <h3>Found</h3>
              {result.items.length === 0 ? (
                <p className="hint">Nothing matched “{result.words.join(", ")}”. Try another word, better light, or Rescan.</p>
              ) : (
                <ol className="scan-list">
                  {result.items.map((it, i) => (
                    <li key={i} className={i === 0 ? "primary" : ""}>
                      <span>{pad(i + 1)}</span> {it.label} <em>{Math.round(it.score * 100)}%</em>
                    </li>
                  ))}
                </ol>
              )}
            </section>
          )}
          {cam.error && <p className="error">{cam.error}</p>}
        </aside>
      </main>
      <footer className="statusbar">
        <span className={`dot ${conn === "open" ? "ok" : "bad"}`} />
        <span>stream: {conn}</span>
        <span className={`dot ${streaming ? "ok" : "bad"}`} />
        <span>{streaming ? `camera ${status?.camera_index} streaming` : placeholder ?? "no camera"}</span>
        <span className={`dot ${result?.items.length ? "ok" : "bad"}`} />
        <span>{readout.toLowerCase()}</span>
        <span className="spacer" />
        {streaming && meta && <span>{meta.fps.toFixed(0)} fps</span>}
      </footer>
      <ModelConsent />
    </>
  );
}
