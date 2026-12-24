"""Offline-only checks of raw A033 H64 traces. Never creates a robot client."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from common import config
from realtime import vector
from robot.trajectory_planner import absolute_targets, plan_chunk
from .maniways_h64_adapter import native_h64_actions


def analyze(record, cfg):
    reply = record["reply"]
    if (reply["model_mode"] != "pickcube" or reply["id"] != record["id"]
            or reply["task_id"] != record["task_id"] or reply["type"] != reply["action_semantics"]):
        raise ValueError("foreign or mismatched A033 response")
    raw = np.asarray(native_h64_actions(reply), dtype=float)
    grip = raw[:, 7]
    observed = np.asarray(vector(record["observed_q"]))
    desired = np.asarray(vector(record["state"]["q_d"]))
    targets = absolute_targets(observed, raw[:, :7])
    delta = np.diff(np.vstack((desired, targets)), axis=0)
    dt = reply["action_interval_s"]
    peak = np.unravel_index(abs(delta).argmax(), delta.shape)
    # Necessary acceleration for identical knot spacing. Interior central
    # differences are triangular weighted averages of continuous acceleration.
    interior = abs(np.diff(delta, axis=0)).max()/dt**2
    limits = dict(velocity_limit_rad_s=cfg["max_velocity_rad_s"],
                  acceleration_limit_rad_s2=cfg["max_acceleration_rad_s2"],
                  low=cfg["hardware_min"], high=cfg["hardware_max"])
    reason = ""
    try:
        plan_chunk(desired, targets, interval_s=dt, preserve_timing=True, **limits)
    except ValueError as exc:
        reason = str(exc)
    action_seed, prior_seed = reply.get("probe_pair", (None,None))
    return dict(request_id=record["id"], task_id=record["task_id"], history=record["has_history"],
                action_seed=action_seed, prior_seed=prior_seed,
                j3_displacement_rad=targets[-1][2]-observed[2],
                grip_min=grip.min(), grip_max=grip.max(), grip_invalid=int((abs(grip)>1).sum()),
                close_rows=int((grip<=cfg["gripper_close_threshold"]).sum()),
                start_error_rad=abs(observed-desired).max(),
                measured_dq_max=abs(np.array(vector(record["state"]["dq"]))).max(),
                first_rad=abs(delta[0]).max(), peak_rad=abs(delta[peak]),
                peak_step=peak[0]+1, peak_joint=peak[1]+1,
                delta_bad_rows=int((abs(delta).max(axis=1)>cfg["max_delta_rad"]).sum()),
                min_speed=abs(delta).max()/dt, min_start_accel=2*abs(delta[0]).max()/dt**2,
                min_interior_accel=interior, min_stop_accel=2*abs(delta[-1]).max()/dt**2,
                native_rejection=reason)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    cfg = config("robot")
    with args.trace.open() as f:
        rows = [analyze(json.loads(line), cfg) for line in f if line.strip()]
    if not rows:
        parser.error("empty trace")
    if args.csv:
        with args.csv.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    print(f"blocks={len(rows)} grip_rejected={sum(r['grip_invalid']>0 for r in rows)} "
          f"grip_invalid_rows={sum(r['grip_invalid'] for r in rows)} "
          f"arm_native_rejected={sum(bool(r['native_rejection']) for r in rows)}")
    for task in dict.fromkeys(r["task_id"] for r in rows):
        warm = [r for r in rows if r["task_id"] == task and r["history"]]
        if warm:
            j3 = [r["j3_displacement_rad"] for r in warm]
            print(f"task={task} action_seed={warm[0]['action_seed']} prior_seed={warm[0]['prior_seed']} "
                  f"history_n={len(warm)} J3_displacement_rad=[{min(j3):.5f},{max(j3):.5f}]")
    for key, limit in (("first_rad",cfg["max_delta_rad"]),("peak_rad",cfg["max_delta_rad"]),
                       ("min_speed",cfg["max_velocity_rad_s"]),
                       *((k,cfg["max_acceleration_rad_s2"]) for k in
                         ("min_start_accel","min_interior_accel","min_stop_accel"))):
        values = np.array([row[key] for row in rows])
        print(f"{key} median={np.median(values):.6f} max={max(values):.6f} "
              f"over_limit={sum(values>limit)}/{len(rows)}")


if __name__ == "__main__":
    main()
