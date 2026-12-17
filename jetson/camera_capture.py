import base64

import cv2
import numpy as np

from common import VIEWS


class Cameras:
    def __init__(self, cfg, live):
        self.cfg = cfg
        self.streams = {}
        if live:
            try:
                for name in VIEWS:
                    cap = cv2.VideoCapture(cfg["devices"][name])
                    self.streams[name] = cap
                    if not cap.isOpened():
                        raise RuntimeError(f"cannot open {name}")
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["width"])
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["height"])
                    cap.set(cv2.CAP_PROP_FPS, cfg["fps"])
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                self.close()
                raise

    def close(self):
        for cap in self.streams.values():
            cap.release()

    def capture(self):
        for name, cap in self.streams.items():
            if not cap.grab():
                raise RuntimeError(f"grab failed: {name}")
        frames = {}
        for i, name in enumerate(VIEWS):
            if self.streams:
                ok, frame = self.streams[name].retrieve()
                if not ok:
                    raise RuntimeError(f"retrieve failed: {name}")
            else:
                frame = np.zeros((self.cfg["height"], self.cfg["width"], 3), np.uint8)
                frame[:, :, i] = 128
            ok, data = cv2.imencode(".jpg", frame, [
                cv2.IMWRITE_JPEG_QUALITY, self.cfg["jpeg_quality"]])
            if not ok:
                raise RuntimeError("JPEG encoding failed")
            frames[name] = base64.b64encode(data).decode("ascii")
        return frames
