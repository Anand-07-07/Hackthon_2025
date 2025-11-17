"""Text-to-speech manager."""

from __future__ import annotations

import queue
import threading
from typing import Optional

import pyttsx3


class TTSManager:
    def __init__(self, enabled: bool = True) -> None:
        self._enabled = enabled
        self._engine: Optional[pyttsx3.Engine] = pyttsx3.init() if enabled else None
        self._queue: "queue.Queue[str]" = queue.Queue()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._stop_event = threading.Event()
        if enabled:
            self._thread.start()

    def _worker(self) -> None:
        assert self._engine is not None
        while not self._stop_event.is_set():
            try:
                text = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            self._engine.say(text)
            self._engine.runAndWait()
            self._queue.task_done()

    def speak(self, text: str) -> None:
        if not self._enabled or not text:
            return
        self._queue.put(text)

    def stop(self) -> None:
        if not self._enabled:
            return
        self._stop_event.set()
        self._thread.join(timeout=2.0)
        if self._engine is not None:
            self._engine.stop()

    def __enter__(self) -> "TTSManager":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()
