"""Offline-only A033 three-step fitting comparison. No controller or retiming."""
import argparse
import json
from pathlib import Path

import numpy as np

from common import config
from robot.trajectory_planner import (_native_curve, check_stop_and_jerk,
                                      sample_curve, validate_trajectory)
from robot.trajectory_safety import fit_knots
from .analyze_a033 import analyze
from .maniways_h64_adapter import NATIVE_INTERVAL_S
from .rdt_async import style_identity


def compare(start, targets, tolerance, cfg):
    low, high = np.array(cfg["hardware_min"]), np.array(cfg["hardware_max"])
    fitted = fit_knots(start, targets, tolerance, low, high)
    curve = _native_curve(start, fitted, NATIVE_INTERVAL_S)
    _, _, speed, accel = sample_curve(curve)
    reasons = []
    try:
        validate_trajectory(curve, low=low, high=high,
                            velocity_limit_rad_s=cfg["max_velocity_rad_s"],
                            acceleration_limit_rad_s2=cfg["max_acceleration_rad_s2"])
    except ValueError as exc:
        reasons.append(str(exc))
    try:
        check_stop_and_jerk(curve, cfg["sim_jerk_rad_s3"])
    except ValueError as exc:
        reasons.append(str(exc))
    return dict(tolerance_rad=tolerance, knots_rad=fitted.tolist(),
                error_rad=float(abs(fitted-targets).max()),
                speed_rad_s=float(speed.max()), accel_rad_s2=float(accel.max()),
                rejected_by=reasons)


def fit(record, cfg, tolerance):
    export = []
    # analyze validates the request/response and decodes all 64 rows via absolute_h64.
    info = analyze(record, cfg, export=export)
    data = export[0]
    start = np.array(data["state"]["q_d"], dtype=float)
    targets = np.array(data["q_abs_rad"][:3])
    return dict(task_id=record["task_id"], request_id=record["id"], executable=False,
                stationary=bool(info["measured_dq_max"] <= .005 and
                                info["start_error_rad"] <= cfg["expected_state_tolerance_rad"]),
                start_rad=start.tolist(), grip_raw=data["grip_raw"][:3],
                arm_ns=data["arm_due_offset_ns"][:3], grip_ns=data["grip_offset_ns"][:3],
                # Necessary rest-to-rest bound, even with unlimited jerk.
                endpoint_rad=float(abs(targets[-1]-start).max()),
                configured=compare(start, targets, cfg["fit_max_error_rad"], cfg),
                experiment=compare(start, targets, tolerance, cfg))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--tolerance", type=float, default=.005, help="offline only, rad")
    args = parser.parse_args()
    cfg = config("robot")
    rows, seen, styles = [], set(), {}
    with args.trace.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            key = record["task_id"], record["id"]
            style = style_identity(record["reply"])
            if key in seen or styles.setdefault(key[0], style) != style:
                raise ValueError("duplicate request or changed task style")
            seen.add(key)
            rows.append(fit(record, cfg, args.tolerance))
    if not rows:
        parser.error("empty trace")
    if args.out:
        with args.out.open("x") as stream:
            for row in rows:
                print(json.dumps(row, allow_nan=False), file=stream)
    bound = cfg["max_acceleration_rad_s2"]*(3*NATIVE_INTERVAL_S)**2/4
    print(f"blocks={len(rows)} stationary={sum(r['stationary'] for r in rows)} "
          f"duration_ms=150 execution=disabled rest_bound_rad={bound:.7f} "
          f"endpoint_over_bound={sum(r['endpoint_rad'] > bound for r in rows)} "
          f"min_endpoint_rad={min(r['endpoint_rad'] for r in rows):.6f}")
    for name in ("configured", "experiment"):
        curves = [r[name] for r in rows]
        print(name, "tolerance_rad=", curves[0]["tolerance_rad"],
              "rejected=", sum(bool(c["rejected_by"]) for c in curves))
        for field in ("speed_rad_s", "accel_rad_s2", "error_rad"):
            values = [c[field] for c in curves]
            print(f"{field} median={np.median(values):.6f} max={max(values):.6f}")


if __name__ == "__main__":
    main()
