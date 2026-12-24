"""Offline RTX replay of a Jetson --audit-dir capture. No network or robot."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from .vla_model import create_model
from realtime import ABSOLUTE_H64


def replay(model, directory):
    meta = json.loads((directory / "audit.json").read_text(encoding="utf-8"))
    reply = meta["reply"]
    pair = tuple(reply["probe_pair"])
    expected = reply["prediction_state"]
    if pair != (0, 0) or expected["action_sampling"]["last_draw"]["draw_index"] != 1:
        raise ValueError("expected first full-history 0/0 audit")
    qpos = meta["qpos"]
    previous, current = [
        {key: cv2.cvtColor(cv2.imread(str(directory / f"{when}_{key}.png")), cv2.COLOR_BGR2RGB)
         for key in model._VIEW_MAP.values()} for when in ("previous", "current")]
    model.begin_task(reply["task_id"], probe_pair=pair)

    def predict(history):
        return model.predict(current, qpos[:7], meta["instruction"],
                             image_history=[history, current], gripper_position_m=qpos[7],
                             absolute_h64=reply["action_semantics"] == ABSOLUTE_H64)

    predict(None)  # same frozen current frame, initializes z and consumes draw zero
    policy = model.policy
    original = policy.model.predict_action
    tensors = {}

    def capture(*args, **kwargs):
        observer = kwargs["noise_observer"]

        def observe(noise):
            observer(noise)
            tensors["noise"] = noise.detach().cpu().numpy().copy()

        tensors["state"] = args[3].detach().cpu().numpy().copy()
        kwargs["noise_observer"] = observe
        result = original(*args, **kwargs)
        tensors["unified"] = result.detach().cpu().numpy().copy()
        return result

    with patch.object(policy.model, "predict_action", capture):
        actions = predict(previous)
    actual = policy.prediction_state
    if (actual["input_sha256"] != expected["input_sha256"] or
            actual["action_sampling"]["last_draw"]["noise_sha256"] !=
            expected["action_sampling"]["last_draw"]["noise_sha256"] or
            model.task_style_z != reply["style_z"]):
        raise ValueError("replay input, noise or style mismatch")
    np.testing.assert_allclose(actions, reply["actions"], rtol=0, atol=1e-6)
    from data.hdf5_pickcube_dataset import STATE_INDICES
    tensors["normalized_action"] = tensors["unified"][0][:, STATE_INDICES]
    tensors["physical_action"] = policy.normalizer.decode_action(tensors["unified"][0])
    with (directory / "rtx_replay.npz").open("xb") as output:
        np.savez(output, **tensors)
    print("Verified input, noise, style and H64 replay. Wrote rtx_replay.npz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    replay(create_model(), args.directory)
