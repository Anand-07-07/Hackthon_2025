"""Camera capture utilities."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

LOGGER = logging.getLogger(__name__)


@dataclass
class Frame:
    data: Optional["cv2.Mat"]
    timestamp: float


class CameraStream:
    """Threaded frame grabber that supports USB and network sources."""

    def __init__(self, source: str, warmup: float = 1.0) -> None:
        self._source = self._parse_source(source)
        self._warmup = warmup
        self._capture: cv2.VideoCapture | None = None
        self._frame_lock = threading.Lock()
        self._frame: Frame | None = None
        self._thread: threading.Thread | None = None
        self._running = False
        self._fallback = False

    @property
    def is_fallback(self) -> bool:
        return self._fallback

    @staticmethod
    def _parse_source(source: str) -> int | str:
        if len(source) <= 3 and source.isdigit():
            return int(source)
        return source

    def start(self) -> None:
        if self._running:
            return
        self._capture = self._open_capture()
        if self._capture is None:
            LOGGER.warning("Unable to open camera source %s; falling back to synthetic frames.", self._source)
            self._running = True
            self._fallback = True
            self._thread = threading.Thread(target=self._fallback_loop, daemon=True)
            self._thread.start()
            return
        if self._warmup:
            time.sleep(self._warmup)
        self._running = True
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _reader_loop(self) -> None:
        assert self._capture is not None
        while self._running:
            ok, frame = self._capture.read()
            timestamp = time.time()
            if ok:
                with self._frame_lock:
                    self._frame = Frame(data=frame, timestamp=timestamp)
            else:
                time.sleep(0.01)

    def _fallback_loop(self) -> None:
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(
            blank,
            "Camera unavailable",
            (40, 220),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            blank,
            "Using synthetic frames",
            (40, 270),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        while self._running:
            timestamp = time.time()
            with self._frame_lock:
                self._frame = Frame(data=blank.copy(), timestamp=timestamp)
            time.sleep(1 / 30)

    def _open_capture(self) -> cv2.VideoCapture | None:
        backends: list[tuple[str, cv2.VideoCapture]] = []
        def _build(backend: Optional[int] = None) -> cv2.VideoCapture:
            if backend is None:
                return cv2.VideoCapture(self._source)
            return cv2.VideoCapture(self._source, backend)

        if isinstance(self._source, int):
            backends.append(("DirectShow", _build(cv2.CAP_DSHOW)))
            msmf = getattr(cv2, "CAP_MSMF", None)
            if msmf is not None:
                backends.append(("MediaFoundation", _build(msmf)))
            backends.append(("Auto", _build(cv2.CAP_ANY)))
        else:
            backends.append(("Default", _build()))
            backends.append(("Auto", _build(cv2.CAP_ANY)))

        for name, capture in backends:
            if capture.isOpened():
                LOGGER.info("Camera source %s opened using %s backend.", self._source, name)
                return capture
            capture.release()
        return None

    def read(self) -> Frame | None:
        with self._frame_lock:
            return self._frame

    def stop(self) -> None:
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._capture is not None:
            self._capture.release()
        self._capture = None
        self._frame = None

    def __enter__(self) -> "CameraStream":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()
