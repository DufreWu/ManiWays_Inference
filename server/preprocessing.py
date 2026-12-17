import base64
import cv2
import numpy as np

from common import VIEWS, joints


def preprocess(obs):
    if not isinstance(obs["instruction"], str) or set(obs["images"]) != set(VIEWS):
        raise ValueError("invalid observation")
    images = {}
    for name in VIEWS:
        data = base64.b64decode(obs["images"][name], validate=True)
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("invalid JPEG")
        images[name] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return images, joints(obs["q"]), obs["instruction"]
