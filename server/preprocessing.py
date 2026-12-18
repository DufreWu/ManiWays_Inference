import base64
import cv2
import numpy as np

from common import VIEWS, joints


def preprocess(obs):
    if not isinstance(obs["instruction"], str) or set(obs["images"]) != set(VIEWS):
        raise ValueError("invalid observation")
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
    images = {}
    for name in VIEWS:
        data = base64.b64decode(obs["images"][name], validate=True)
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("invalid JPEG")
        images[name] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return images, joints(obs["q"]), obs["instruction"], metadata
