"""Logging setup helper."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path


def get_logger(
    name: str,
    level: str | None = None,
    log_file: str | Path | None = None,
) -> logging.Logger:
    """Return a configured logger without duplicating handlers."""
    logger = logging.getLogger(name)
    resolved_level = (level or os.getenv("DEEPFAKE_LOG_LEVEL", "INFO")).upper()
    logger.setLevel(getattr(logging, resolved_level, logging.INFO))

    if not logger.handlers:
        fmt = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(fmt)
        logger.addHandler(stream_handler)

        if log_file is not None:
            path = Path(log_file)
            path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(path, encoding="utf-8")
            file_handler.setFormatter(fmt)
            logger.addHandler(file_handler)

    logger.propagate = False
    return logger
