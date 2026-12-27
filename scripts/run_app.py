"""Launcher script for the Streamlit Deepfake Detection & Reliability Analysis System."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "app" / "app.py"


def main() -> int:
    if not APP_PATH.exists():
        print(f"Error: Streamlit entrypoint not found at {APP_PATH}", file=sys.stderr)
        return 1
    cmd = [sys.executable, "-m", "streamlit", "run", str(APP_PATH), *sys.argv[1:]]
    print(f"Launching: {' '.join(cmd)}")
    return subprocess.call(cmd, cwd=str(PROJECT_ROOT))


if __name__ == "__main__":
    raise SystemExit(main())
