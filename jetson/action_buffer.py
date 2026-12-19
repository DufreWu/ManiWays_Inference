from collections import deque
import time

from common import joints


class ActionBuffer:
    def __init__(self, reply, request_id, started, cfg):
        if reply["id"] != request_id or reply["type"] != "joint_delta_rad":
            raise ValueError("unexpected response")
        actions = reply["actions"]
        if not isinstance(actions, list) or not 1 <= len(actions) <= 64:
            raise ValueError("invalid action count")
        self.queue = deque(joints(a) for a in actions)
        if any(abs(x) > cfg["max_delta_rad"] for a in self.queue for x in a):
            raise ValueError("joint delta exceeds limit")
        self.deadline = started + cfg["max_age_s"]

    def pop(self):
        if time.monotonic() >= self.deadline:
            self.queue.clear()
            raise TimeoutError("observation expired")
        return self.queue.popleft()
