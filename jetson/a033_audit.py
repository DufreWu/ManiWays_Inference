"""Opt-in export of one frozen History 2 pair, verified against RTX policy digests."""
import base64
import hashlib
import json
from pathlib import Path

import numpy as np

from common import config
from .maniways_h64_adapter import absolute_h64
from server.preprocessing import preprocess
from server.vla_model import PickCubeModel


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def export(directory, obs, reply):
    _, q, _, _, history, finger = preprocess(dict(obs, q=list(obs["q"])))
    qpos = np.asarray([*q, finger, finger], dtype=np.float64)
    hashes = {"qpos": digest(qpos)}
    files = {}
    for when, group, encoded in zip(("previous", "current"), history, obs["image_history"]):
        hashes[when] = {}
        for slot, camera in PickCubeModel._VIEW_MAP.items():
            rgb = group[camera]
            if rgb.shape != (384, 384, 3) or rgb.dtype != np.uint8:
                raise ValueError("unexpected A033 image format")
            hashes[when][slot] = digest(rgb)
            files[f"{when}_{camera}.png"] = base64.b64decode(encoded[camera], validate=True)
    if hashes != reply["prediction_state"]["input_sha256"]:
        raise ValueError("Jetson pixels or qpos differ from RTX policy input")
    if reply["id"] != obs["id"] or reply["task_id"] != obs["task_id"]:
        raise ValueError("foreign audit reply")
    actions = np.asarray(absolute_h64(reply, q), dtype=np.float64)
    out = Path(directory)
    out.mkdir(mode=0o700, exist_ok=False)
    for name, data in files.items():
        (out / name).write_bytes(data)
    np.save(out / "absolute_actions.npy", actions)
    meta = dict(qpos=qpos.tolist(), instruction=obs["instruction"], reply=reply,
                views=PickCubeModel._VIEW_MAP, serials=config("camera")["serial_numbers"])
    (out / "audit.json").write_text(json.dumps(meta, indent=2, allow_nan=False))
    print(f"verified RTX RGB hashes=6/6 qpos=match audit={out}", flush=True)
