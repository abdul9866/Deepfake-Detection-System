"""Build a clean, versioned customer distribution ZIP package.

Excludes restricted datasets, credentials, .env secrets, virtualenvs, caches,
temporary files, large smoke-test artifacts, and existing release ZIPs.
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

EXCLUDE_DIR_NAMES = {
    ".git",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ipynb_checkpoints",
    ".vscode",
    ".idea",
    "tmp",
    "temp",
    "dist",
    "build",
}

EXCLUDE_REL_PREFIXES = (
    "data/raw/",
    "data/processed/",
    "data/external/",
    "data/splits/",
    "models/checkpoints/",
    "models/calibration/",
    "reports/runs/",
    "reports/figures/",
    "reports/explanations/",
    "reports/metrics/",
    "reports/release/",
)

KEEP_EXACT = {
    "models/checkpoints/README.md",
    "data/README.md",
    "models/README.md",
    "reports/README.md",
}

EXCLUDE_FILES = {".env", "secrets.toml", ".DS_Store", "Thumbs.db", "desktop.ini"}
EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".pt", ".pth", ".onnx", ".zip", ".log", ".pem", ".key"}


def should_include(path: Path) -> bool:
    rel = path.relative_to(PROJECT_ROOT).as_posix()
    if rel in KEEP_EXACT:
        return True
    if any(part in EXCLUDE_DIR_NAMES for part in path.parts):
        return False
    if path.name in EXCLUDE_FILES or path.suffix.lower() in EXCLUDE_SUFFIXES:
        return False
    if any(rel.startswith(prefix) for prefix in EXCLUDE_REL_PREFIXES):
        return False
    return True


def build_release_zip(version: str = "v1.0.0", output_dir: Path | None = None) -> Path:
    out_dir = output_dir or (PROJECT_ROOT / "reports" / "release")
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"Deepfake-Detection-System-{version}.zip"

    root_prefix = f"Deepfake-Detection-System-{version}"
    count = 0
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(PROJECT_ROOT.rglob("*")):
            if not file_path.is_file():
                continue
            if not should_include(file_path):
                continue
            arcname = f"{root_prefix}/{file_path.relative_to(PROJECT_ROOT).as_posix()}"
            zf.write(file_path, arcname=arcname)
            count += 1

    print(f"Created release ZIP: {zip_path} ({count} files packaged)")
    return zip_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Package a clean versioned ZIP release.")
    parser.add_argument("--version", type=str, default="v1.0.0", help="Release tag (e.g., v1.0.0).")
    args = parser.parse_args()
    build_release_zip(version=args.version)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
