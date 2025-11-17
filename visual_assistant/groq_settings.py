"""Utilities for loading persisted Groq configuration."""

from __future__ import annotations

import json
import pathlib
from typing import Any, Dict

_SETTINGS_PATH = pathlib.Path(__file__).with_name("groq_settings.json")


def load_settings() -> Dict[str, Any]:
    """Return persisted Groq settings if available."""
    if not _SETTINGS_PATH.exists():
        return {}
    try:
        with _SETTINGS_PATH.open("r", encoding="ascii") as handle:
            data = json.load(handle)
    except Exception:
        return {}
    if not isinstance(data, dict):
        return {}
    return data


def get_setting(key: str, default: Any | None = None) -> Any:
    """Helper to access a single Groq setting value."""
    return load_settings().get(key, default)


def save_settings(**updates: Any) -> None:
    """Persist provided Groq settings to disk."""
    settings = load_settings()
    changed = False
    for key, value in updates.items():
        if value is None:
            continue
        if settings.get(key) == value:
            continue
        settings[key] = value
        changed = True
    if not changed:
        return
    with _SETTINGS_PATH.open("w", encoding="ascii") as handle:
        json.dump(settings, handle, indent=2, sort_keys=True)
        handle.write("\n")
