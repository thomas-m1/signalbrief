from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path

from pydantic import BaseModel

from signalbrief.models import Event

DEFAULT_STATE_ROOT = ".signalbrief_state"


class SeenEvent(BaseModel):
    """One event the tracker has already surfaced, and when it first did.

    Identity only -- no records, no evidence text. The file is committed and
    read in diffs, so it must stay small and legible.
    """

    key: str
    entity: str
    event_type: str
    announcement_date: date | None = None
    headline: str
    first_seen: datetime


def state_path_for(config_name: str,
                   root: str | Path = DEFAULT_STATE_ROOT) -> Path:
    return Path(root) / f"{config_name}.json"


class StateStore:
    """Every event ever reported, as JSON on disk.

    JSON rather than a database: diffable, reviewable, and committable as an
    eval fixture. `git log` on this file is the tracker's audit trail.
    """

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._events: dict[str, SeenEvent] = {}
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            raw = json.loads(self._path.read_text())
        except (json.JSONDecodeError, OSError):
            # Losing memory degrades to "everything looks new" -- bad, but the
            # brief still ships. Crashing here loses it entirely.
            return
        for item in raw.get("seen", []):
            try:
                seen = SeenEvent.model_validate(item)
            except ValueError:
                continue
            self._events[seen.key] = seen

    @property
    def seen(self) -> list[SeenEvent]:
        return list(self._events.values())

    def get(self, key: str) -> SeenEvent | None:
        return self._events.get(key)

    def record(self, event: Event, now: datetime) -> None:
        """Remember an event. A second sighting never moves `first_seen`."""
        if event.key in self._events:
            return
        self._events[event.key] = SeenEvent(
            key=event.key,
            entity=event.entity,
            event_type=event.event_type,
            announcement_date=event.announcement_date,
            headline=event.headline,
            first_seen=now,
        )

    def save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"seen": [s.model_dump(mode="json") for s in self.seen]}
        self._path.write_text(json.dumps(payload, indent=2))
