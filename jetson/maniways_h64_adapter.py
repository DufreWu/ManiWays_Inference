"""Keep ManiWays H64 actions on their native 20 Hz timeline.

This adapter deliberately does not interpolate, resample, or silently extend a
chunk. Dynamic infeasibility is left to the robot trajectory validator, which
must reject the chunk rather than alter the model timeline.
"""

from __future__ import annotations

import math
from realtime import ABSOLUTE_H64, vector
from typing import Any


NATIVE_HORIZON = 64
NATIVE_INTERVAL_S = 0.05


def native_h64_actions(reply: dict[str, Any], *, allow_absolute=False) -> list[list[float]]:
    """Validate and return an unmodified native H64 action chunk."""
    if type(reply.get("horizon")) is not int or reply["horizon"] != NATIVE_HORIZON:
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
    if any(type(x) not in (int, float) or not math.isfinite(x)
           for row in actions for x in row):
        raise ValueError("nonfinite H64 output")
    if reply.get("model_mode") == "pickcube" and (
            any(len(row) != 8 for row in actions) or interval != NATIVE_INTERVAL_S or
            (reply.get("action_semantics") != "joint_delta_rad_plus_gripper" and
             not (allow_absolute and reply.get("action_semantics") == ABSOLUTE_H64)) or
            reply.get("units") != ["rad"] * 7 + ["normalized"] or
            reply.get("joint_order") != [f"J{i}" for i in range(1, 8)]):
        raise ValueError("PickCube requires H64x8 at 20 Hz with ordered J1-J7 and gripper")
    return actions


def absolute_h64(reply, observed_q):
    """Decode explicitly labelled realtime A033 output once, preserving raw grip."""
    from .closed_loop import targets_from_deltas
    if reply.get("model_mode") != "pickcube" or reply.get("type") != reply.get("action_semantics"):
        raise ValueError("invalid PickCube action semantics")
    q = vector(observed_q)
    rows = native_h64_actions(reply, allow_absolute=True)
    if reply["type"] != ABSOLUTE_H64:
        rows = targets_from_deltas(q, rows)
    return tuple(vector(row, 8) for row in rows)
