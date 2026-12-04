#!/usr/bin/env python3
"""Start Targetcam with one command, on Windows, macOS and Linux:

    python run.py

What it needs on your machine: Python 3.10+ (you are running it) and, once, Node.js 20.9+ to build the web page.
Nothing is installed without asking. If something is missing it says what and asks first (--yes answers yes):

  1. a virtual environment `.venv` with the backend packages (numpy, opencv-python, fastapi, uvicorn) from PyPI
  2. the web page, built once into apps/web/out with pnpm (the page's npm packages are installed for that)

Then the backend starts and serves the page and the API on one address (default http://localhost:8000) and your
browser opens. Ctrl+C stops it. AI models are not part of this: the app asks before downloading each of them.

Options:  --port N   --host ADDR   --no-browser   --yes   --rebuild-web   --hands
--hands also installs `mediapipe` (about 100 MB with its helpers), needed only for the word "hand" in Terminator and
Robocop's AI method. The hand model itself (8 MB) is downloaded later, after the app asks.
Setting TARGETCAM_PYTHON=<python> uses that interpreter as it is (no .venv, no package check).
"""
import argparse
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT / "apps" / "backend"
WEB = ROOT / "apps" / "web"
VENV = ROOT / ".venv"
PACKAGES = ["numpy>=1.26", "opencv-python>=4.9", "fastapi>=0.115", "uvicorn[standard]>=0.30"]
IMPORTS = "import numpy, cv2, fastapi, uvicorn"
MIN_PYTHON = (3, 10)


def venv_python() -> Path:
    return VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def ask(question: str, yes: bool) -> bool:
    if yes:
        print(f"{question} yes (--yes)")
        return True
    if not sys.stdin.isatty():
        print(f"{question} (no terminal to ask in: run again with --yes to agree)")
        return False
    return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")


def run(cmd: list, cwd: Path | None = None) -> int:
    return subprocess.call([str(c) for c in cmd], cwd=cwd)


def has_packages(python: str | Path) -> bool:
    return subprocess.call([str(python), "-c", IMPORTS], stderr=subprocess.DEVNULL) == 0


def backend_python(yes: bool) -> str | None:
    """The interpreter that has the backend packages, creating the venv (after asking) when needed."""
    given = os.environ.get("TARGETCAM_PYTHON")
    if given:
        if has_packages(given):
            return given
        print(f"TARGETCAM_PYTHON={given} lacks {IMPORTS[len('import '):]}.")
        return None
    if venv_python().exists() and has_packages(venv_python()):
        return str(venv_python())
    if not ask(f"Create {VENV.name}/ and install {', '.join(p.split('>')[0] for p in PACKAGES)} from PyPI?", yes):
        print("Without them the backend cannot start. Install them yourself or run again and answer yes.")
        return None
    if not venv_python().exists() and run([sys.executable, "-m", "venv", VENV]) != 0:
        print("Could not create the virtual environment (on Debian/Ubuntu: sudo apt install python3-venv).")
        return None
    if run([venv_python(), "-m", "pip", "install", *PACKAGES]) != 0:
        print("pip could not install the packages (see above).")
        return None
    return str(venv_python())


def pnpm_command() -> list[str] | None:
    if shutil.which("pnpm"):
        return ["pnpm"]
    if shutil.which("corepack"):  # ships with Node: runs the pnpm version the repo asks for
        return ["corepack", "pnpm"]
    return None


def web_built() -> bool:
    return (WEB / "out" / "index.html").is_file()


def build_web(yes: bool) -> bool:
    pnpm = pnpm_command()
    if pnpm is None:
        print("The web page is not built yet and Node.js was not found.\n"
              "Install Node.js 20.9+ from https://nodejs.org (it includes corepack, which provides pnpm) and run again.")
        return False
    if not ask("Build the web page now? (installs its npm packages with pnpm, a few minutes the first time)", yes):
        return False
    if run([*pnpm, "install", "--frozen-lockfile"], ROOT) != 0 or run([*pnpm, "--filter", "@targetcam/web", "build"], ROOT) != 0:
        print("Building the web page failed (see above).")
        return False
    return web_built()


def wait_and_open(host: str, port: int) -> None:
    for _ in range(100):
        try:
            with socket.create_connection((host, port), timeout=0.3):
                break
        except OSError:
            time.sleep(0.3)
    else:
        return
    webbrowser.open(f"http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{port}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Start Targetcam (backend and web page) with one command.")
    parser.add_argument("--port", type=int, default=int(os.environ.get("TARGETCAM_PORT", 8000)))
    parser.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to reach it from other devices (no password!)")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--yes", "-y", action="store_true", help="answer yes to the questions")
    parser.add_argument("--rebuild-web", action="store_true", help="build the web page again")
    parser.add_argument("--hands", action="store_true", help="install mediapipe for hand detection (optional, large)")
    args = parser.parse_args()

    if sys.version_info < MIN_PYTHON:
        print(f"Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]}+ is needed, this is {sys.version.split()[0]}.")
        return 1
    python = backend_python(args.yes)
    if python is None:
        return 1
    if args.hands and subprocess.call([python, "-c", "import mediapipe"], stderr=subprocess.DEVNULL) != 0:
        if ask("Install mediapipe from PyPI for hand detection? (about 100 MB with its helpers)", args.yes):
            if run([python, "-m", "pip", "install", "mediapipe"]) != 0:
                print("pip could not install mediapipe (see above); everything except the word \"hand\" still works.")
    if args.rebuild_web or not web_built():
        if not build_web(args.yes):
            print("Continuing without the web page: only the API runs (for development: pnpm dev:web).")

    print(f"Targetcam: http://localhost:{args.port}   (Ctrl+C stops)")
    if not args.no_browser and web_built():
        threading.Thread(target=wait_and_open, args=(args.host, args.port), daemon=True).start()
    server = subprocess.Popen(
        [python, "-X", "faulthandler", "-m", "uvicorn", "app.main:app", "--host", args.host, "--port", str(args.port)],
        cwd=BACKEND,
    )
    signal.signal(signal.SIGTERM, lambda *_: server.terminate())  # `kill` stops the server too, not only Ctrl+C
    try:
        return server.wait()
    except KeyboardInterrupt:  # the terminal sent Ctrl+C to the server as well; give it time to stop
        try:
            return server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
            return 0


if __name__ == "__main__":
    sys.exit(main())
