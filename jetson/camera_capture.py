import base64
import importlib
import time

import cv2
import numpy as np

from common import VIEWS


class Cameras:
    """Three ZED cameras, addressed by serial number and keyed by robot view."""

    def __init__(self, cfg, live):
        self.cfg = cfg
        self.streams = {}
        self._sl = None
        self.last_capture_metadata = {}
        if live:
            try:
                self._sl = self._load_zed_sdk()
                serials = cfg["serial_numbers"]
                if set(serials) != set(VIEWS):
                    raise ValueError("serial_numbers must define front, left, and wrist")
                if len(set(serials[name] for name in VIEWS)) != len(VIEWS):
                    raise ValueError("camera serial numbers must be unique")

                resolution = self._enum_value(
                    self._sl.RESOLUTION, cfg.get("resolution", "HD720"), "resolution"
                )
                depth_mode = self._enum_value(
                    self._sl.DEPTH_MODE, cfg.get("depth_mode", "NONE"), "depth mode"
                )
                for name in VIEWS:
                    serial = int(serials[name])
                    if serial <= 0:
                        raise ValueError(f"invalid serial number for {name}: {serial}")
                    params = self._sl.InitParameters()
                    params.camera_resolution = resolution
                    params.camera_fps = int(cfg["fps"])
                    params.depth_mode = depth_mode
                    params.set_from_serial_number(serial)
                    camera = self._sl.Camera()
                    status = camera.open(params)
                    if status != self._sl.ERROR_CODE.SUCCESS:
                        raise RuntimeError(
                            f"cannot open {name} ZED camera {serial}: {status}"
                        )
                    self.streams[name] = {
                        "camera": camera,
                        "serial_number": serial,
                        "calibration": {},
                    }
                    self.streams[name]["calibration"] = self._calibration(camera)
            except Exception:
                self.close()
                raise

    @staticmethod
    def _load_zed_sdk():
        try:
            sl = importlib.import_module("pyzed.sl")
        except ImportError as exc:
            raise RuntimeError(
                "pyzed SDK module is unavailable; install the ZED SDK Python wrapper"
            ) from exc
        return sl

    @staticmethod
    def _enum_value(enum_type, name, label):
        try:
            return getattr(enum_type, str(name).upper())
        except AttributeError as exc:
            raise ValueError(f"unsupported ZED {label}: {name}") from exc

    @staticmethod
    def _camera_parameters(camera_parameters):
        result = {}
        for source, target in (
            ("fx", "fx"),
            ("fy", "fy"),
            ("cx", "cx"),
            ("cy", "cy"),
            ("k1", "k1"),
            ("k2", "k2"),
            ("p1", "p1"),
            ("p2", "p2"),
            ("k3", "k3"),
        ):
            value = getattr(camera_parameters, source, None)
            if value is not None:
                result[target] = float(value)
        image_size = getattr(camera_parameters, "image_size", None)
        if image_size is not None:
            result["image_size"] = {
                "width": int(image_size.width),
                "height": int(image_size.height),
            }
        disto = getattr(camera_parameters, "disto", None)
        if disto is not None:
            result["distortion"] = [float(value) for value in np.asarray(disto).flat]
        return result

    def _calibration(self, camera):
        parameters = camera.get_camera_information().camera_configuration.calibration_parameters
        calibration = {}
        for side in ("left_cam", "right_cam"):
            value = getattr(parameters, side, None)
            if value is not None:
                calibration[side[:-4] if side.endswith("_cam") else side] = self._camera_parameters(value)
        stereo_transform = getattr(parameters, "stereo_transform", None)
        if stereo_transform is not None:
            matrix = getattr(stereo_transform, "m", None)
            if matrix is not None:
                calibration["stereo_transform"] = np.asarray(matrix, dtype=float).tolist()
        return calibration

    def close(self):
        for stream in self.streams.values():
            stream["camera"].close()
        self.streams.clear()

    def capture(self):
        return self.encode_frames(self.capture_rgb())

    def capture_rgb(self):
        """Own the pixels before the SDK releases its Mat. Keep encoding off the grab loop."""
        if self.streams:
            for name, stream in self.streams.items():
                status = stream["camera"].grab()
                if status != self._sl.ERROR_CODE.SUCCESS:
                    raise RuntimeError(f"grab failed for {name}: {status}")

        self.grab_done_ns = time.monotonic_ns()
        synthetic_stamp = time.time_ns()
        frames = {}
        metadata = {}
        for i, name in enumerate(VIEWS):
            if self.streams:
                stream = self.streams[name]
                camera = stream["camera"]
                image = self._sl.Mat()
                status = camera.retrieve_image(
                    image, self._sl.VIEW.LEFT, self._sl.MEM.CPU
                )
                if status != self._sl.ERROR_CODE.SUCCESS:
                    raise RuntimeError(f"retrieve failed for {name}: {status}")
                frame = np.asarray(image.get_data())
                if frame.ndim != 3 or frame.shape[2] < 3:
                    raise RuntimeError(f"invalid RGB image returned by {name}")
                # cvtColor owns its output and drops the ZED alpha channel.
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                timestamp = camera.get_timestamp(self._sl.TIME_REFERENCE.IMAGE)
                timestamp_ns = int(timestamp.get_nanoseconds())
                camera_metadata = {
                    "serial_number": stream["serial_number"],
                    "timestamp_ns": timestamp_ns,
                    "calibration": stream["calibration"],
                }
            else:
                height = int(self.cfg["height"])
                width = int(self.cfg["width"])
                frame = np.zeros((height, width, 3), np.uint8)
                frame[:, :, i] = 128
                camera_metadata = {
                    "serial_number": None,
                    "timestamp_ns": synthetic_stamp,
                    "calibration": None,
                }

            frames[name] = frame
            metadata[name] = camera_metadata
        self.last_capture_metadata = metadata
        return frames

    def encode_frames(self, pixels):
        frames = {}
        for name, frame in pixels.items():
            if self.cfg.get("pickcube_lossless"):
                from pickcube_views import PickCubeViews
                frame = PickCubeViews.training_view(frame, name)
                extension, options = ".png", [cv2.IMWRITE_PNG_COMPRESSION, 1]
            else:
                extension, options = ".jpg", [cv2.IMWRITE_JPEG_QUALITY, self.cfg["jpeg_quality"]]
            # cv2.imencode expects BGR channel order.
            ok, data = cv2.imencode(
                extension, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), options,
            )
            if not ok:
                raise RuntimeError("image encoding failed")
            frames[name] = base64.b64encode(data).decode("ascii")
        return frames
