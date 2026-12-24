"""Bounded observation history on the Jetson monotonic timeline."""
from collections import deque
import math
import threading
import time
import uuid

from common import VIEWS, joints
from .observation_manager import require_live_cameras


class History:
    def __init__(self, capacity):
        self.items = deque(maxlen=capacity)

    def push(self, stamp, item):
        if not math.isfinite(stamp) or (self.items and stamp <= self.items[-1][0]):
            raise ValueError("non-monotonic sample")
        self.items.append((stamp, item))

    def nearest(self, stamp, tolerance):
        sample = min(self.items, key=lambda x: abs(x[0]-stamp), default=None)
        return sample if sample and abs(sample[0]-stamp) <= tolerance else None


class ObservationProcessor:
    """Readers never compare a Panda/RTX clock with the Jetson clock."""

    def __init__(self, cameras, robot, camera_cfg, cfg, live, projection=None):
        self.images, self.states = History(12), History(64)
        self.cameras, self.robot, self.camera_cfg = cameras, robot, camera_cfg
        self.live, self.projection = live, projection
        self.skew = float(cfg["observation_max_skew_s"])
        self.age = float(cfg["max_age_s"])
        self.interval = float(cfg["model_action_interval_s"])
        self.period = 1 / float(camera_cfg["fps"])
        self.state_period = float(cfg["state_poll_s"])
        if not all(math.isfinite(x) and x > 0 for x in
                   (self.skew, self.age, self.interval, self.period, self.state_period)):
            raise ValueError("invalid observation timing configuration")
        self.changed = threading.Condition()
        self.stop = threading.Event()
        self.error = None
        self.threads = []
        self.last_stamps = {}
        self.offset = time.monotonic() - time.time()

    def _images(self):
        images = self.cameras.capture()
        metadata = self.cameras.last_capture_metadata
        if self.live:
            require_live_cameras(metadata, self.camera_cfg, self.age)
        stamps = {name: metadata[name]["timestamp_ns"] for name in VIEWS}
        if any(stamps[k] <= self.last_stamps.get(k, 0) for k in stamps):
            raise ValueError("camera timestamp repeated or reversed")
        self.last_stamps = stamps
        if (max(stamps.values()) - min(stamps.values())) / 1e9 > self.skew:
            return None
        stamp = sum(stamps.values()) / 3e9 + self.offset
        if not -self.skew <= time.monotonic() - stamp <= self.age:
            raise ValueError("camera clock changed or frame expired")
        return stamp, (images, metadata)

    def _state(self):
        before = time.monotonic()
        state = self.robot.state()
        after = time.monotonic()
        if state.get("collision") or state.get("stop_requested"):
            raise RuntimeError("robot collision or stop reported")
        for key in ("q", "q_d", "dq"):
            joints(state[key])
        if self.live and (state.get("feedback_source") != "measured" or
                          len(state.get("O_T_EE") or []) != 16 or
                          not all(map(math.isfinite, state["O_T_EE"]))):
            raise ValueError("missing measured end-effector pose")
        if not math.isfinite(state["gripper_position_m"]) or state["gripper_position_m"] < 0:
            raise ValueError("invalid measured gripper position")
        age = state["feedback_age_s"]
        if not 0 <= age <= self.age or after - before > 2*self.skew:
            return None
        # Server feedback_age_s includes its wait for the gripper. Only the
        # remaining round trip is split into estimated request/response transit.
        transit = max(0., after - before - age)
        state["_uncertainty_s"] = transit / 2
        return after - age - transit / 2, state

    def _pump(self, history, read, period):
        try:
            while not self.stop.is_set():
                start = time.monotonic()
                sample = read()
                if sample is not None:
                    with self.changed:
                        history.push(*sample)
                        self.changed.notify_all()
                self.stop.wait(max(0, period - (time.monotonic()-start)))
        except Exception as exc:
            with self.changed:
                self.error = exc
                self.changed.notify_all()

    def __enter__(self):
        for args in ((self.images, self._images, self.period),
                     (self.states, self._state, self.state_period)):
            thread = threading.Thread(target=self._pump, args=args, daemon=True)
            self.threads.append(thread)
            thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        with self.changed:
            self.changed.notify_all()
        for thread in self.threads:
            thread.join()

    def check(self):
        with self.changed:
            if self.error:
                raise RuntimeError(f"observation stream failed: {self.error}") from self.error
            if self.stop.is_set():
                raise RuntimeError("observation stream closed")
            for history in (self.images, self.states):
                if history.items and time.monotonic() - history.items[-1][0] > self.age:
                    raise TimeoutError("observation stream stale")

    def observe(self, instruction, history):
        start = time.monotonic()
        with self.changed:
            while True:
                self.check()
                remaining = start + self.age - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("no synchronized observation")
                if self.images.items:
                    stamp, (images, metadata) = self.images.items[-1]
                    state_sample = self.states.nearest(stamp, self.skew)
                    pair = self.images.nearest(stamp-self.interval, min(self.period, self.interval/2))
                    if state_sample and any(
                            abs(metadata[k]["timestamp_ns"]/1e9 + self.offset - state_sample[0])
                            + state_sample[1]["_uncertainty_s"] > self.skew for k in VIEWS):
                        state_sample = None
                    if stamp >= start and state_sample and (not history or pair):
                        _, state = state_sample
                        previous = pair[1][0] if history else None
                        if history and any(abs((metadata[k]["timestamp_ns"] -
                                pair[1][1][k]["timestamp_ns"])/1e9 - self.interval) >
                                min(self.period, self.interval/2) for k in VIEWS):
                            self.changed.wait(remaining)
                            continue
                        break
                self.changed.wait(remaining)
        if self.projection:
            previous, images = self.projection(previous, images, metadata, state)
        obs = dict(id=uuid.uuid4().hex, instruction=instruction, images=images,
                   image_history=[previous, images], camera_metadata=metadata,
                   q=state["q"], robot_state_id=state["state_id"],
                   gripper_position_m=state["gripper_position_m"])
        return min(stamp, state_sample[0]), obs, state.get("closed_loop")
