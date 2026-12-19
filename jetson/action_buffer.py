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
        if any(abs(x) > cfg["max_delta_rad"] for a in self.queue for x in a):
            raise ValueError("joint delta exceeds limit")
        self.deadline = started + cfg["max_age_s"]

    def pop(self):
        if time.monotonic() >= self.deadline:
            self.queue.clear()
            raise TimeoutError("observation expired")
        return self.queue.popleft()
