"""Utility helpers."""

from __future__ import annotations

import contextlib
import logging
import os
from pathlib import Path
from typing import Iterator


logger = logging.getLogger("visual_assistant")


def configure_logging() -> None:
    level = os.getenv("VISUAL_ASSISTANT_LOG", "INFO").upper()
    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


@contextlib.contextmanager
def suppress_torch_warnings() -> Iterator[None]:
    try:
        import warnings

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*CUDA initialization.*")
            warnings.filterwarnings("ignore", message=".*torchvision.*")
            yield
    except ImportError:
        yield


def ensure_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
