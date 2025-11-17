"""Target selection and lifecycle management."""

from __future__ import annotations

import collections
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Iterable, MutableMapping


@dataclass(slots=True)
class Target:
    label: str
    added_at: datetime = field(default_factory=datetime.utcnow)
    last_seen: datetime | None = None
    active: bool = True

    def mark_seen(self) -> None:
        self.last_seen = datetime.utcnow()


class TargetRegistry:
    """Tracks requested target objects and their recency."""

    def __init__(self, initial_targets: Iterable[str] | None = None) -> None:
        self._targets: MutableMapping[str, Target] = collections.OrderedDict()
        if initial_targets:
            for label in initial_targets:
                self.add(label)

    def add(self, label: str) -> Target:
        key = label.strip().lower()
        target = Target(label=key)
        self._targets[key] = target
        return target

    def mark_seen(self, label: str) -> None:
        key = label.strip().lower()
        target = self._targets.get(key)
        if target:
            target.mark_seen()

    def clear(self) -> None:
        self._targets.clear()

    def remove(self, label: str) -> None:
        key = label.strip().lower()
        self._targets.pop(key, None)

    def get_active(self) -> list[Target]:
        return [t for t in self._targets.values() if t.active]

    def prune_inactive(self, ttl: timedelta) -> None:
        now = datetime.utcnow()
        stale = [key for key, target in self._targets.items() if target.last_seen and now - target.last_seen > ttl]
        for key in stale:
            self._targets.pop(key, None)

    def snapshot(self) -> list[str]:
        return list(self._targets.keys())
