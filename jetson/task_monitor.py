"""One Jetson task, with separate motion completion and goal evidence."""
import json
import time
from common import ROOT, joints

TASK_FILE = ROOT / "dashboard/logs/closed_loop.json"


class TaskMonitor:
    def __init__(self, task_id, *, goal_check=None, path=None):
        self.path = path or TASK_FILE
        self.goal_check = goal_check
        self.record = dict(task_id=task_id, phase="created", success=None)

    def update(self, phase, **fields):
        self.record.update(phase=phase, updated_mono=time.monotonic(), **fields)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix("." + self.record["task_id"] + ".tmp")
        tmp.write_text(json.dumps(self.record, allow_nan=False))
        tmp.replace(self.path)

    def __enter__(self):
        self.update("predicting")
        return self

    def finish(self, state, endpoint, tolerance):
        if state.get("collision") or state.get("stop_requested"):
            raise RuntimeError("robot fault at task completion")
        if any(abs(a-b) > tolerance for a, b in zip(joints(state["q"]), joints(endpoint))):
            raise ValueError("measured final position differs from the closed-loop endpoint")
        grasped = state.get("gripper_is_grasped") is True
        goal = self.goal_check(state) if self.goal_check else None
        success = False if not grasped else goal
        if success is not None and type(success) is not bool:
            raise ValueError("invalid goal evidence")
        self.update("completed", grasped=grasped, success=success)

    def __exit__(self, kind, exc, tb):
        if exc is not None:
            self.update("cancelled" if isinstance(exc, KeyboardInterrupt) else "failed",
                        error=str(exc), success=False)


def task_info(task_id):
    if not task_id:
        return None
    try:
        record = json.loads(TASK_FILE.read_text())
        if record.get("task_id") == task_id:
            return record
    except (OSError, ValueError):
        return None
