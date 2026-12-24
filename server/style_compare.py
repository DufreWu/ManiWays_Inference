"""Offline A033 style comparison. No network or robot dependencies."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from server.vla_model import PickCubeModel, create_model

REFS = ("p01-A", "p01-B", "p02-A")
VIEWS = tuple(PickCubeModel._VIEW_MAP)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def pack(root, audit, output):
    import h5py
    manifest = json.loads((root / "manifest.json").read_text())
    data = {}
    for ref in REFS:
        meta = manifest["records"][ref]
        path = root / meta["path"]
        if digest(path) != meta["sha256"]:
            raise ValueError(f"{ref} checksum mismatch")
        with h5py.File(path) as f:
            q = f["observations/qpos"][:]
            a = f["action"][:]
            if (not f["metadata/device_success"][()] or
                    f["metadata/execution_id"][()].decode() != meta["execution_id"] or
                    a.shape != (meta["actions"], 8) or q.shape != (len(a)+1, 9) or
                    not np.isfinite(a).all() or not np.isfinite(q).all() or
                    not np.array_equal(q[:, :7], f["observations/Q"][:]) or
                    not np.array_equal(q[:, 7], f["robot/hand_width_m"][:]/2) or
                    not np.array_equal(q[:, 7], q[:, 8]) or
                    f.attrs["command_semantics"] != "next_sample_callback_target_rad_and_current_planner_hand_intent"):
                raise ValueError(f"{ref} invalid demonstration")
            close = int(np.flatnonzero(a[:, 7] == -1)[0])
            steps = [0, 1, close-32]
            if not 1 < steps[-1] <= len(a)-64:
                raise ValueError("insufficient reference horizon")
            data[ref+"_q"] = q
            data[ref+"_sha"] = meta["sha256"]
            data[ref+"_steps"] = steps
            data[ref+"_expert"] = np.stack([a[t:t+64] for t in steps])
            indices = [0, 1, close-33, close-32]
            if not f["timeline/valid"][:][indices].all():
                raise ValueError("invalid RGB timeline")
            for view in VIEWS:
                images = f["observations/images/"+view][indices]
                if images.shape != (4,384,384,3) or images.dtype != np.uint8:
                    raise ValueError("expected native RGB images")
                data[ref+"_"+view] = images
            print(ref, "Q", q.shape, "steps", steps)
    if audit:
        import cv2
        meta = json.loads((audit / "audit.json").read_text())
        data["live_q"] = np.asarray([meta["qpos"]], dtype=float)
        data["live_instruction"] = meta["instruction"]
        for view, key in PickCubeModel._VIEW_MAP.items():
            data["live_"+view] = np.stack([
                cv2.cvtColor(cv2.imread(str(audit / f"{when}_{key}.png")), cv2.COLOR_BGR2RGB)
                for when in ("previous","current")])
    with output.open("xb") as stream:
        np.savez_compressed(stream, **data)
    print(output, digest(output))


def encode(policy, data):
    import torch
    from eval_sim.pickcube_policy import inference_context
    identity = policy.identity
    if (identity["global_step"] != 12000 or identity["weights"] != "ema" or
            identity["compute_dtype"] != "torch.float32" or policy.precision != "fp32" or
            policy.manifest["dataset_name"] != "maniways_air_goal_real" or
            policy.model.posterior.training):
        raise ValueError("expected frozen A033@12000 EMA FP32 AirGoal")
    styles = {}
    with inference_context(policy.device, "fp32"):
        for ref in REFS:
            q = torch.as_tensor(data[ref+"_q"][:, :7], dtype=torch.float32,
                                device=policy.device).unsqueeze(0)
            valid = torch.ones(q.shape[:2], dtype=torch.bool, device=q.device)
            mu, _ = policy.model.posterior(q, valid)
            if mu.shape != (1,policy.model.body_style_config["latent_dim"]) or not torch.isfinite(mu).all():
                raise ValueError("invalid posterior mean")
            styles[ref] = mu[0].cpu().tolist()
    return styles


def queries(data, source):
    live = source == "live"
    steps = [0] if live else data[source+"_steps"]
    def frame(i):
        return {v: data[source+"_"+v][i] for v in VIEWS}
    for i, t in enumerate(steps):
        prev, cur = (0,1) if live else [(None,0),(0,1),(2,3)][i]
        yield (int(t), data[source+"_q"][t], None if prev is None else frame(prev),
               frame(cur), None if live else data[source+"_expert"][i])


def compare(policy, data, styles):
    results = []
    for source in REFS + (("live",) if "live_q" in data else ()):
        controls = {}
        for ref in ("prior",) + REFS:
            options = {"prior_seed": 0} if ref == "prior" else {"style_z": styles[ref]}
            policy.reset(0, **options)
            fixed = options.get("style_z")
            for t, q, previous, current, expert in queries(data, source):
                a = np.asarray(policy.predict(q, previous, current))
                state = policy.prediction_state
                draw = state["action_sampling"]["last_draw"]
                z = policy.style_state["z"]
                if fixed is None:
                    fixed = z
                if (a.shape != (64,8) or not np.isfinite(a).all() or not draw["completed"]
                        or not z or not np.isfinite(z).all() or z != fixed):
                    raise ValueError("invalid prediction or changed style")
                key = (state["input_sha256"], draw["noise_sha256"], draw["draw_index"])
                if controls.setdefault(t,key) != key:
                    raise ValueError("unpaired input or action noise")
                row = dict(source=source, step=t, style=ref, z=z, draw=draw,
                           input_sha256=key[0], absolute_h64=a.tolist(),
                           first_rad=float(abs(a[0,:7]-q[:7]).max()),
                           grip_outside=int((abs(a[:,7])>1).sum()))
                if expert is not None:
                    diff = a-expert
                    row.update(arm_mae_rad=float(abs(diff[:,:7]).mean()),
                               first_error_rad=float(abs(diff[0,:7]).max()),
                               grip_mae=float(abs(diff[:,7]).mean()))
                results.append(row)
                print(source, t, ref, "first_rad", round(row["first_rad"],6),
                      "arm_mae_rad", row.get("arm_mae_rad"), "grip_outside", row["grip_outside"])
    return results


def run(bundle, output):
    if output.exists():
        raise FileExistsError(output)
    with np.load(bundle, allow_pickle=False) as archive:
        data = dict(archive)
    policy = create_model().policy
    if "live_instruction" in data and str(data["live_instruction"]) != policy.manifest["instruction"]:
        raise ValueError("audit instruction mismatch")
    styles = encode(policy, data)
    results = compare(policy, data, styles)
    report = dict(executable=False, bundle_sha256=digest(bundle),
                  weights_sha256=policy.identity["weights_sha256"],
                  posterior_mean=styles, predictions=results)
    with output.open("x") as stream:
        json.dump(report, stream, allow_nan=False)
    print("predictions",len(results),"output",output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("pack")
    p.add_argument("dataset", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--audit", type=Path)
    r = sub.add_parser("run")
    r.add_argument("bundle", type=Path)
    r.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "pack":
        pack(args.dataset, args.audit, args.output)
    else:
        run(args.bundle, args.output)
