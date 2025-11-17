"""Keyboard trigger management."""

from __future__ import annotations

import logging
from typing import Callable

import keyboard

logger = logging.getLogger(__name__)


class HotkeyManager:
    def __init__(self) -> None:
        self._registered: list[int] = []

    def register(self, hotkey: str, callback: Callable[[], None]) -> None:
        try:
            handler_id = keyboard.add_hotkey(hotkey, callback)
            self._registered.append(handler_id)
            logger.info("Registered hotkey '%s'", hotkey)
        except (keyboard.KeyboardEventHandlerError, ValueError) as exc:
            logger.error("Failed to register hotkey %s: %s", hotkey, exc)

    def clear(self) -> None:
        for handler_id in self._registered:
            keyboard.remove_hotkey(handler_id)
        self._registered.clear()

    def wait(self) -> None:
        try:
            keyboard.wait()
        except KeyboardInterrupt:
            logger.info("Hotkey manager interrupted")

    def __enter__(self) -> "HotkeyManager":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.clear()
