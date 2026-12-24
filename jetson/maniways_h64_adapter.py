"""Keep ManiWays H64 actions on their native 20 Hz timeline.

This adapter deliberately does not interpolate, resample, or silently extend a
chunk. Dynamic infeasibility is left to the robot trajectory validator, which
must reject the chunk rather than alter the model timeline.
"""

from __future__ import annotations

import math
from typing import Any


NATIVE_HORIZON = 64
NATIVE_INTERVAL_S = 0.05


def native_h64_actions(reply: dict[str, Any]) -> list[list[float]]:
    """Validate and return an unmodified native H64 action chunk."""
    if int(reply.get("horizon", -1)) != NATIVE_HORIZON:
        raise ValueError(f"expected model horizon {NATIVE_HORIZON}")
    interval = reply.get("action_interval_s")
    if (
        type(interval) not in (int, float)
        or not math.isfinite(interval)
        or not math.isclose(float(interval), NATIVE_INTERVAL_S, rel_tol=0.01, abs_tol=1e-6)
    ):
        raise ValueError("expected native 20 Hz model action interval")
    actions = reply.get("actions")
    if not isinstance(actions, list) or len(actions) != NATIVE_HORIZON:
        raise ValueError(f"expected {NATIVE_HORIZON} model actions")
    if any(not isinstance(action, list) or len(action) not in (7, 8) for action in actions):
        raise ValueError("expected 7 arm dimensions with an optional gripper dimension")
    return actions
