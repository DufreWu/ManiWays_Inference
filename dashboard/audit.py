"""Bounded in-memory and JSON-lines audit logging for dashboard actions."""

from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import threading
import time
from typing import Any


class AuditLog:
    def __init__(self, path: Path | str, capacity: int = 500):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.events = deque(maxlen=capacity)
        self.lock = threading.Lock()

    def record(self, event: str, **details: Any) -> dict[str, Any]:
        entry = {"timestamp": time.time(), "event": event, **details}
        encoded = json.dumps(entry, allow_nan=False, sort_keys=True)
        with self.lock:
            self.events.append(entry)
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(encoded + "\n")
        return entry

    def recent(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.lock:
            values = list(self.events)
        return values[-max(1, min(limit, 500)):]
