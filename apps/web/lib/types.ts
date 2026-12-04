import type { EmotionReading } from "./emotion";

/** JSON message sent by the backend before each JPEG on /ws/stream. */
export interface FrameMeta {
  seq: number;
  ts: number;
  width: number;
  height: number;
  min: number;
  max: number;
  center: number;
  min_xy: [number, number];
  max_xy: [number, number];
  vmin: number;
  vmax: number;
  fps: number;
}

/** Response of GET /api/status. */
export interface CameraStatus {
  state: "stopped" | "connecting" | "streaming" | "disconnected";
  error: string | null;
  camera_index: number | null;
  fps: number;
  width: number | null;
  height: number | null;
  frames: number;
}

export const COLORMAPS = ["predator", "inferno", "jet", "hot", "bone", "turbo", "plasma"] as const;
export type Colormap = (typeof COLORMAPS)[number];
export type Rotation = 0 | 90 | 180 | 270;

/** Body/response of GET and POST /api/config (always send the full object). */
export interface Config {
  colormap: Colormap;
  range_mode: "auto" | "manual";
  vmin: number | null;
  vmax: number | null;
  offset: number;
  mirror: boolean;
  rotate: Rotation;
}

export type Unit = "C" | "F";

// ---- Robocop mode ----

export interface CameraInfo {
  index: number;
  width: number;
  height: number;
}

export type TargetState = "no_target" | "locked" | "lost";

export interface RobocopTarget {
  x: number; // pixel box in the camera image
  y: number;
  w: number;
  h: number;
  cx: number; // centre
  cy: number;
  dx: number; // centre offset from the image centre, -1..1
  dy: number;
  shape: [number, number][] | null; // outline polygon in image pixels, null: draw the box
  emotion: EmotionReading | null; // expression of a face target while emotion reading is on
}

/** JSON message sent by /ws/robocop before each JPEG. */
export interface RobocopMeta {
  seq: number;
  ts: number;
  width: number;
  height: number;
  state: TargetState;
  target: RobocopTarget | null;
  fps: number;
}

export interface AiInfo {
  best_label: string | null; // best match in the latest run, even below the cut-off
  best_score: number | null;
  ms: number | null; // time of the latest detection
  runs: number;
  min_score: number; // cut-off: lower finds more, with more false hits
}

/** Response of GET /api/robocop/status. */
export interface RobocopStatus {
  state: "stopped" | "connecting" | "streaming" | "disconnected";
  error: string | null;
  camera_index: number | null;
  fps: number;
  width: number | null;
  height: number | null;
  method: string;
  methods: string[];
  tracker: string | null; // lock: "mil" | "csrt" | "vit"; color: learned hue, e.g. "hue 40°"
  note: string | null; // why the last lock attempt failed
  needs_selection: boolean; // true: the user draws a box; false: the method finds the target itself
  prompt: string; // what the AI method looks for, e.g. "face, cup"
  words: string[]; // everything the AI method can find
  ai: AiInfo | null; // AI method only: what the model scored in its latest run
  mirror: boolean; // image flipped left-right
  emotion: {
    enabled: boolean;
    ready: boolean;
    error: string | null;
    sensitivity: number; // how easily a non-neutral expression wins over neutral (1..8)
    calibrated: boolean; // a resting face has been recorded
    calibrating: boolean; // recording it right now
  }; // facial expression reading
  target: TargetState;
}

// ---- Terminator mode: the scan (one request; the web page repeats it) ----

export interface ScanItem {
  label: string; // "face", "cup", ...
  score: number; // 0..1
  x: number; // box in pixels of the scanned picture
  y: number;
  w: number;
  h: number;
  outline: [number, number][] | null; // the object's real boundary in picture pixels (null: faces, or no cut-out)
}

/** Response of POST /api/robocop/scan. */
export interface ScanResult {
  width: number;
  height: number;
  ts: number;
  words: string[];
  note: string | null; // e.g. a model that is missing for one of the words
  items: ScanItem[]; // best first
}

/** One entry of GET /api/models: a model file some feature can use, and whether the user has agreed to fetch it. */
export interface ModelInfo {
  key: string;
  title: string;
  purpose: string;
  file: string;
  url: string;
  source: string; // the project page, where the licence is
  size_mb: number;
  folder: string;
  state: "present" | "downloading" | "error" | "needed" | "declined" | "absent";
  error: string | null;
  downloaded_mb: number; // fetched so far while downloading
  total_mb: number; // the size the server announced (else the size listed in the spec)
}
