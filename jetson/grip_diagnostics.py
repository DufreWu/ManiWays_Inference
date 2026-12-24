"""Read-only output classification. Never schedules events or changes predictions."""
from collections import Counter

from realtime import vector


def grip_labels(values, cfg):
    close, opened = vector((cfg["gripper_close_threshold"], cfg["gripper_open_threshold"]), 2)
    if not -1 <= close < opened <= 1:
        raise ValueError("invalid gripper thresholds")
    return tuple("below" if g < -1 else "above" if g > 1 else
                 "close" if g <= close else "open" if g >= opened else "hold"
                 for g in vector(values, 64))


def grip_summary(labels):
    counts = Counter(labels)
    return "grip_rows " + " ".join(f"{key}={counts[key]}" for key in
                                   ("open", "hold", "close", "above", "below"))
