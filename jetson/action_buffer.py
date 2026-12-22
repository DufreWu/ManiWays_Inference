from collections import deque
import math
import time

from common import joints


class ActionBuffer:
    def __init__(self, reply, request_id, started, cfg):
        if reply["id"] != request_id or reply["type"] != "joint_delta_rad":
            raise ValueError("unexpected response")
        actions = reply["actions"]
        if not isinstance(actions, list) or not 1 <= len(actions) <= 64:
            raise ValueError("invalid action count")
        interval = reply.get("action_interval_s")
        if interval is not None and (not isinstance(interval, (int, float)) or
                                     not math.isfinite(interval) or interval < 0):
            raise ValueError("invalid model action interval")
        if cfg.get("model_action_interval_s") is not None and interval not in (None, 0.0):
            if not math.isclose(interval, cfg["model_action_interval_s"],
                                rel_tol=0.01, abs_tol=1e-6):
                raise ValueError("model action interval disagrees with robot configuration")
        if cfg["trajectory_duration_s"] <= 0:
            raise ValueError("trajectory duration must be positive")
        self.action_interval_s = interval
        self.queue = deque(joints(a) for a in actions)
        limit = float(cfg["max_delta_rad"])
        violations = [
            (abs(value), step, joint, value)
            for step, action in enumerate(self.queue)
            for joint, value in enumerate(action)
            if abs(value) > limit
        ]
        if violations:
            magnitude, step, joint, value = max(violations)
            raise ValueError(
                f"joint delta exceeds limit: step={step}, J{joint + 1}={value:.6f} rad, "
                f"abs={magnitude:.6f} rad, limit={limit:.6f} rad"
            )
        self.deadline = started + cfg["max_age_s"]

    def pop(self):
        if time.monotonic() >= self.deadline:
            self.queue.clear()
            raise TimeoutError("observation expired")
        return self.queue.popleft()
