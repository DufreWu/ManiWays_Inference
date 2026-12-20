"""Thread-safe camera snapshots for the operator dashboard."""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any

from common import VIEWS
from jetson.camera_capture import Cameras


class CameraDashboardService:
    """Expose one synchronized three-camera snapshot at a time."""

    def __init__(self, cfg: dict[str, Any], *, live: bool = False, cameras: Cameras | None = None):
        self.cfg = cfg
        self.cameras = cameras or Cameras(cfg, live)
        self.live = bool(live or cameras and cameras.streams)
        self.lock = threading.Lock()
        self.image_history = deque(maxlen=2)

    def observation_frames(self):
        with self.lock:
            images = self.cameras.capture()
            metadata = dict(self.cameras.last_capture_metadata)
            self.image_history.append(dict(images))
            history = list(self.image_history)
        if len(history) == 1:
            history = [history[0], history[0]]
        return images, metadata, history

    def snapshot(self) -> dict[str, Any]:
        images, metadata, _ = self.observation_frames()
        captured_at_ns = time.time_ns()

        labels = self.cfg.get("labels", {})
        models = self.cfg.get("models", {})
        views = []
        for name in VIEWS:
            view_metadata = dict(metadata.get(name) or {})
            views.append(
                {
                    "id": name,
                    "label": labels.get(name, name.title()),
                    "model": models.get(name, "ZED"),
                    "image": images[name],
                    "serial_number": view_metadata.get("serial_number"),
                    "timestamp_ns": view_metadata.get("timestamp_ns"),
                }
            )
        return {
            "live": self.live,
            "captured_at_ns": captured_at_ns,
            "views": views,
        }

    def close(self):
        with self.lock:
            self.cameras.close()
