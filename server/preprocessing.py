import base64
import math

import cv2
import numpy as np

from common import VIEWS, joints


def _decode_images(encoded):
    if not isinstance(encoded, dict) or set(encoded) != set(VIEWS):
        raise ValueError("expected front, left, and wrist images")
    images = {}
    for name in VIEWS:
        if not isinstance(encoded[name], str):
            raise ValueError(f"invalid encoded image: {name}")
        try:
            data = base64.b64decode(encoded[name], validate=True)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"invalid Base64 image: {name}") from exc
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"invalid JPEG image: {name}")
        images[name] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return images


def preprocess(obs):
    if not isinstance(obs.get("instruction"), str):
        raise ValueError("invalid instruction")
    images = _decode_images(obs.get("images"))
    metadata = obs.get("camera_metadata", {})
    if metadata and set(metadata) != set(VIEWS):
        raise ValueError("invalid camera metadata")
    for name in VIEWS:
        camera = metadata.get(name, {})
        if camera and (
            not isinstance(camera.get("timestamp_ns"), int)
            or "serial_number" not in camera
            or "calibration" not in camera
        ):
            raise ValueError(f"invalid camera metadata: {name}")

    history_encoded = obs.get("image_history")
    image_history = None
    if history_encoded is not None:
        if not isinstance(history_encoded, list) or len(history_encoded) != 2:
            raise ValueError("image_history must contain two frames")
        # A null oldest frame means "no history yet", as at the start of a task.
        image_history = [None if frame is None else _decode_images(frame)
                         for frame in history_encoded]
        if history_encoded[-1] != obs["images"]:
            raise ValueError("current images must equal the newest image_history frame")

    gripper_position_m = obs.get("gripper_position_m")
    if gripper_position_m is not None and (
        type(gripper_position_m) not in (int, float)
        or not math.isfinite(gripper_position_m)
    ):
        raise ValueError("invalid gripper_position_m")
    return (
        images,
        joints(obs.get("q")),
        obs["instruction"],
        metadata,
        image_history,
        gripper_position_m,
    )
