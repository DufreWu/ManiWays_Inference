import math
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
VIEWS = ("front", "left", "wrist")


def config(name):
    return yaml.safe_load((ROOT / "config" / f"{name}.yaml").read_text(encoding="utf-8"))


def joints(values):
    if not isinstance(values, list) or len(values) != 7 or not all(
        type(x) in (int, float) and math.isfinite(x) for x in values
    ):
        raise ValueError("expected seven finite joint values")
    return values
