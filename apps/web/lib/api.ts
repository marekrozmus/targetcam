/**
 * Where the backend is. Served by the backend itself (`python run.py`) the page and the API share one address, so
 * paths are relative. The Next dev server (port 3000) is a different origin and talks to the backend on port 8000.
 * NEXT_PUBLIC_API_URL overrides both ("" = same origin).
 */
function backendUrl(): string {
  const fixed = process.env.NEXT_PUBLIC_API_URL;
  if (fixed !== undefined) return fixed.replace(/\/$/, "");
  if (typeof window === "undefined") return ""; // building the static page: nothing is fetched then
  const { protocol, hostname, port } = window.location;
  return port === "3000" ? `${protocol}//${hostname}:8000` : "";
}

function socketUrl(path: string): string {
  const base = backendUrl();
  if (base) return base.replace(/^http/, "ws") + path;
  if (typeof window === "undefined") return path;
  return `${window.location.protocol === "https:" ? "wss:" : "ws:"}//${window.location.host}${path}`;
}

export const API_URL = backendUrl();
export const WS_URL = socketUrl("/ws/stream");
export const ROBOCOP_WS_URL = socketUrl("/ws/robocop");
