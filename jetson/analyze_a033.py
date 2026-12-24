"""Offline-only checks of raw A033 H64 traces. Never creates a robot client."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from common import config
from realtime import CAMERAS, Context, STEP, VERSION, unpack, vector
from .grip_diagnostics import grip_labels, grip_summary
from .rdt_async import style_identity
from robot.trajectory_planner import plan_chunk
from .maniways_h64_adapter import absolute_h64


def analyze(record, cfg, *, export=None):
    reply = record["reply"]
    if (reply["model_mode"] != "pickcube" or reply["id"] != record["id"]
            or reply["task_id"] != record["task_id"] or reply["type"] != reply["action_semantics"]):
        raise ValueError("foreign or mismatched A033 response")
    raw = np.asarray(absolute_h64(reply, record["observed_q"]), dtype=float)
    grip = raw[:, 7]
    labels = grip_labels(grip.tolist(), cfg)
    observed = np.asarray(vector(record["observed_q"]))
    desired = np.asarray(vector(record["state"]["q_d"]))
    targets = raw[:, :7]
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
    if export is not None:
        context = unpack(record["context"])
        if (not isinstance(context, Context) or reply["context"] != record["context"]
                or (context.request_id,context.task_id) != (record["id"],record["task_id"])
                or reply["protocol"] != VERSION or tuple(reply["camera_order"]) != CAMERAS
                or vector(record["state"]["q"]) != vector(record["observed_q"])
                or not np.isfinite(targets).all()):
            raise ValueError("inconsistent H64 trace context or measured q")
        export.append(dict(
            format="a033-offline-v1", executable=False, context=record["context"],
            has_history=record["has_history"], replay=record["replay"],
            state=record["state"], joint_order=reply["joint_order"],
            style_z=reply["style_z"], style=reply["style"],
            action_seed=action_seed, prior_seed=prior_seed,
            q_abs_rad=targets.tolist(), grip_raw=grip.tolist(), grip_class=labels,
            arm_due_offset_ns=[i*STEP for i in range(1,65)],
            grip_offset_ns=[i*STEP for i in range(64)],
            grip_thresholds=[cfg["gripper_close_threshold"],cfg["gripper_open_threshold"]],
            native_arm_rejection=reason))
    return dict(request_id=record["id"], task_id=record["task_id"], history=record["has_history"],
                action_seed=action_seed, prior_seed=prior_seed,
                j3_displacement_rad=targets[-1][2]-observed[2],
                grip_min=grip.min(), grip_max=grip.max(), grip_invalid=int((abs(grip)>1).sum()),
                close_rows=labels.count("close"), open_rows=labels.count("open"),
                hold_rows=labels.count("hold"), above_rows=labels.count("above"),
                below_rows=labels.count("below"),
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
    parser.add_argument("--export-h64", type=Path, help="new offline JSONL with absolute targets and raw grip")
    args = parser.parse_args()
    cfg = config("robot")
    rows, seen, styles = [], set(), {}
    exports = [] if args.export_h64 else None
    with args.trace.open() as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            if exports is not None:
                key = (record["task_id"],record["id"])
                if key in seen:
                    raise ValueError("duplicate task/request in H64 trace")
                seen.add(key)
                identity = style_identity(record["reply"])
                if styles.setdefault(record["task_id"],identity) != identity:
                    raise ValueError("style changed within trace task")
            rows.append(analyze(record, cfg, export=exports))
    if not rows:
        parser.error("empty trace")
    if exports is not None:
        with args.export_h64.open("x") as f:
            for entry in exports:
                print(json.dumps(entry, allow_nan=False), file=f)
    if args.csv:
        with args.csv.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    print(f"blocks={len(rows)} grip_out_of_range_blocks={sum(r['grip_invalid']>0 for r in rows)} "
          f"grip_invalid_rows={sum(r['grip_invalid'] for r in rows)} "
          f"arm_native_rejected={sum(bool(r['native_rejection']) for r in rows)}")
    print(grip_summary({key: sum(r[key+"_rows"] for r in rows)
                        for key in ("open","hold","close","above","below")}))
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
        label = "above_legacy_delta" if key in ("first_rad","peak_rad") else "over_limit"
        print(f"{key} median={np.median(values):.6f} max={max(values):.6f} "
              f"{label}={sum(values>limit)}/{len(rows)}")


if __name__ == "__main__":
    main()
