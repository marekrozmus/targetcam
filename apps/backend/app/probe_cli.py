"""Probe one camera index in its own process: prints one JSON line (null if it does not work).

  python -m app.probe_cli 0
"""
import json
import sys

from .robocop import _probe_blocking

if __name__ == "__main__":
    print(json.dumps(_probe_blocking(int(sys.argv[1]))))
