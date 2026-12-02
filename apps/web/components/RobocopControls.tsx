"use client";

import { type CameraInfo, type RobocopStatus } from "@/lib/types";
import { PromptField, ScoreSlider } from "./fields";

const METHOD_LABELS: Record<string, string> = {
  color: "Colour (learns the pen's colour)",
  lock: "Lock (OpenCV tracker)",
  ai: "AI detector (finds it by name)",
  auto: "Auto (show a pen, hold it still)",
};

interface Props {
  status: RobocopStatus | null;
  cameras: CameraInfo[] | null;
  scanning: boolean;
  error: string | null;
  streaming: boolean;
  film: boolean;
  onFilm: (v: boolean) => void;
  verdict: boolean;
  onVerdict: (v: boolean) => void;
  showRaw: boolean;
  onShowRaw: (v: boolean) => void;
  onMirror: (v: boolean) => void;
  onScan: () => void;
  /** Send a request to the backend (and take the new status from the answer where there is one). */
  act: (path: string, method: "POST" | "DELETE", body?: unknown) => void;
}

/** The side panel of Robocop mode: camera, target, emotion and detector settings. */
export default function RobocopControls({ status, cameras, scanning, error, streaming, film, onFilm, verdict, onVerdict, showRaw, onShowRaw, onMirror, onScan, act }: Props) {
  return (
  <aside className="controls">
        <section>
          <h3>Camera</h3>
          <select
            value={status && status.state !== "stopped" ? (status.camera_index ?? "") : ""}
            onChange={(e) => e.target.value !== "" && act("/api/robocop/camera", "POST", { index: Number(e.target.value) })}
            disabled={scanning}
          >
            <option value="">{scanning ? "Scanning cameras (up to ~20 s)…" : "Choose a camera…"}</option>
            {cameras?.map((c) => (
              <option key={c.index} value={c.index}>
                Camera {c.index} ({c.width}×{c.height})
              </option>
            ))}
          </select>
          <div className="row">
            <button onClick={onScan} disabled={scanning}>Rescan</button>
            <button onClick={() => act("/api/robocop/stop", "POST")} disabled={!status || status.state === "stopped"}>
              Stop
            </button>
          </div>
          <label className="row">
            <input
              type="checkbox"
              checked={status?.mirror ?? false}
              onChange={(e) => onMirror(e.target.checked)}
              disabled={!status}
            />
            Mirror image
          </label>
          <p className="hint">Like a mirror: moving left moves the picture left. Changing it drops the current lock.</p>
          <label className="row">
            <input
              type="checkbox"
              checked={film}
              onChange={(e) => onFilm(e.target.checked)}
            />
            Film look (scanlines, interlacing)
          </label>
          {cameras && cameras.length === 0 && !scanning && (
            <p className="hint">No visible-light camera found. The thermal camera is not offered here.</p>
          )}
        </section>

        <section>
          <h3>Target</h3>
          <div className="row">
            <button
              onClick={() => act("/api/robocop/target", "DELETE")}
              disabled={!status || status.target === "no_target" || status.method === "ai"}
            >
              Unlock
            </button>
          </div>
          <label className="row">
            <input
              type="checkbox"
              checked={status?.emotion?.enabled ?? false}
              disabled={!status}
              onChange={(e) => act("/api/robocop/emotion", "POST", { enabled: e.target.checked })}
            />
            Read emotions
          </label>
          {status?.emotion?.enabled && (
            <>
              <label className="row">
                <input
                  type="checkbox"
                  checked={verdict}
                  onChange={(e) => onVerdict(e.target.checked)}
                />
                HR verdict (jokes)
              </label>
              <label className="row stack">
                Sensitivity {status.emotion.sensitivity.toFixed(1)}
                <ScoreSlider
                  min={1}
                  max={8}
                  step={0.5}
                  label="Sensitivity"
                  value={status.emotion.sensitivity}
                  onCommit={(v) => act("/api/robocop/emotion", "POST", { sensitivity: v })}
                />
              </label>
              <div className="row">
                <button onClick={() => act("/api/robocop/emotion/calibrate", "POST")} disabled={status.emotion.calibrating}>
                  {status.emotion.calibrating ? "Calibrating…" : status.emotion.calibrated ? "Recalibrate" : "Calibrate resting face"}
                </button>
                {status.emotion.calibrated && (
                  <button onClick={() => act("/api/robocop/emotion/calibrate", "DELETE")}>Reset</button>
                )}
              </div>
              <label className="row">
                <input type="checkbox" checked={showRaw} onChange={(e) => onShowRaw(e.target.checked)} />
                Show raw model output
              </label>
              <p className="hint">
                The model mostly answers neutral or happy; sad is hard for it. <b>Calibrate</b>: look at the camera
                with a relaxed, neutral face for 2 seconds. Afterwards the readout shows how far you are from your
                resting face, which brings out sad, angry and the rest. Without it, raise <b>Sensitivity</b>.
                A smile is easy to read; the rest is a guess. For entertainment only.
              </p>
            </>
          )}
          {status && status.methods.length > 1 && (
            <label className="row stack">
              Method
              <select value={status.method} onChange={(e) => act("/api/robocop/method", "POST", { method: e.target.value })}>
                {status.methods.map((m) => (
                  <option key={m} value={m}>{METHOD_LABELS[m] ?? m}</option>
                ))}
              </select>
            </label>
          )}
          {status?.method === "ai" && (
            <>
              <label className="row stack">
                Look for (words, comma separated)
                <PromptField value={status.prompt} onApply={(v) => act("/api/robocop/prompt", "POST", { prompt: v })} />
              </label>
              {status.ai && (
                <>
                  <p className="hint">
                    {status.ai.best_score === null
                      ? `The model sees nothing like “${status.prompt}” right now.`
                      : `Best match: “${status.ai.best_label}” scores ${status.ai.best_score.toFixed(2)}${
                          status.ai.best_score >= status.ai.min_score ? " (accepted)" : ` (below the cut-off ${status.ai.min_score.toFixed(2)})`
                        }.`}
                  </p>
                  <label className="row stack">
                    Cut-off score {status.ai.min_score.toFixed(2)} (lower finds more, but also false hits)
                    <ScoreSlider
                      value={status.ai.min_score}
                      onCommit={(v) => act("/api/robocop/ai", "POST", { min_score: v })}
                    />
                  </label>
                </>
              )}
            </>
          )}
          <p className="hint">
            {status?.method === "auto"
              ? "No box needed and nothing is downloaded. Hold a pen or pencil up to the camera and keep it still for a moment: the app compares the picture with the background, picks a long thin shape and locks on. Keep the camera still and the lighting steady. Unlock searches again."
              : status?.method === "ai"
              ? `No box needed. It can find: ${status.words.join(", ")}. Face, eye and head use a small face model, the other words a 35 MB object model; each is downloaded once, only after you agree in the window that asks. A pen is too thin for it: use the Auto method.`
              : status?.method === "color"
              ? "Drag a box around the pen. Its colour is learned and followed, and found again if it leaves the picture."
              : "Drag a box around the pen. Only that box is tracked."}
          </p>
        </section>

        {streaming && status && (
          <section>
            <h3>Info</h3>
            <p className="hint">
              {status.width}×{status.height} · {status.fps.toFixed(1)} fps · {status.method}: {status.tracker ?? "no target yet"}
              {status.ai?.ms != null && ` · ${status.ai.ms} ms per detection`}
            </p>
            {status.method === "lock" && status.tracker === "mil" && (
              <p className="hint">Basic tracker. See the README for better ones (CSRT / Vit).</p>
            )}
          </section>
        )}
        {error && <p className="error">{error}</p>}
    </aside>
  );
}
