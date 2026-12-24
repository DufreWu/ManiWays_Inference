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
        self.deferred = bool(camera_cfg.get("pickcube_lossless") and
                             callable(getattr(cameras, "capture_rgb", None)))
        self.last_sync = {}
        self.camera_stats = "no camera samples"
        self.state_stats = "no state samples"
        self.offset = time.monotonic() - time.time()

    def _images(self):
        begin = time.monotonic()
        images = self.cameras.capture_rgb() if self.deferred else self.cameras.capture()
        metadata = self.cameras.last_capture_metadata
        if self.live:
            require_live_cameras(metadata, self.camera_cfg, self.age)
        stamps = {name: metadata[name]["timestamp_ns"] for name in VIEWS}
        if any(stamps[k] <= self.last_stamps.get(k, 0) for k in stamps):
            raise ValueError("camera timestamp repeated or reversed")
        gaps = [round((stamps[k]-self.last_stamps[k])/1e6, 1) for k in VIEWS if k in self.last_stamps]
        self.last_stamps = stamps
        spread = (max(stamps.values()) - min(stamps.values())) / 1e9
        self.camera_stats = (f"grab_ms={(time.monotonic()-begin)*1000:.1f} "
                             f"frame_gaps_ms={gaps} camera_skew_ms={spread*1000:.1f}")
        if spread > self.skew:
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
        self.state_stats = f"state_rtt_ms={(after-before)*1000:.1f} feedback_age_ms={age*1000:.1f}"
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
                    stream = "image" if history is self.images else "state"
                    raise TimeoutError(f"{stream} stream stale: {self.camera_stats} {self.state_stats}")

    def _match(self, start, history):
        tolerance = min(self.period, self.interval/2)
        reason = "waiting for a fresh camera triplet"
        for stamp, (images, metadata) in reversed(self.images.items):
            if stamp < start:
                break
            previous, gaps = None, []
            if history:
                # The closest mean timestamp can hide a dropped frame on one view.
                candidates = sorted(self.images.items, key=lambda x: abs(stamp-self.interval-x[0]))
                for old, (prior, meta) in candidates:
                    if old >= stamp:
                        continue
                    gaps = [(metadata[k]["timestamp_ns"]-meta[k]["timestamp_ns"])/1e9 for k in VIEWS]
                    if all(abs(dt-self.interval) <= tolerance + 1e-12 for dt in gaps):
                        previous = prior
                        break
                if previous is None:
                    reason = f"no History 2 pair within {self.interval*1000:.0f}±{tolerance*1000:.0f} ms"
                    continue
            times = [metadata[k]["timestamp_ns"]/1e9 + self.offset for k in VIEWS]
            def skew(sample):
                t, state = sample
                return max(abs(v-t) for v in times) + state["_uncertainty_s"]
            sample = min(self.states.items, key=skew, default=None)
            if sample is None:
                reason = "no accepted state"
                continue
            if skew(sample) > self.skew:
                reason = f"state skew {skew(sample)*1000:.1f} ms exceeds {self.skew*1000:.1f} ms"
                continue
            self.last_sync = dict(history_ms=[round(dt*1000, 1) for dt in gaps],
                                  state_skew_ms=round(skew(sample)*1000, 1))
            return min(stamp, sample[0]), images, metadata, previous, sample[1]
        self.wait_reason = reason
        return None

    def observe(self, instruction, history):
        start = time.monotonic()
        self.wait_reason = "observation deadline exceeded"
        with self.changed:
            while True:
                self.check()
                match = self._match(start, history)
                remaining = start + self.age - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"no synchronized observation: {self.wait_reason}; "
                                       f"{self.camera_stats} {self.state_stats} "
                                       f"images={len(self.images.items)} states={len(self.states.items)}")
                if match is not None:
                    break
                self.changed.wait(remaining)
        stamp, images, metadata, previous, state = match
        if self.deferred:
            begin = time.monotonic()
            images = self.cameras.encode_frames(images)
            if previous is not None:
                previous = self.cameras.encode_frames(previous)
            self.last_sync["encode_ms"] = round((time.monotonic()-begin)*1000, 1)
        self.check()
        if time.monotonic() - stamp > self.age:
            raise TimeoutError(f"observation expired during encoding: {self.last_sync}")
        if self.projection:
            previous, images = self.projection(previous, images, metadata, state)
        obs = dict(id=uuid.uuid4().hex, instruction=instruction, images=images,
                   image_history=[previous, images], camera_metadata=metadata,
                   q=state["q"], robot_state_id=state["state_id"],
                   gripper_position_m=state["gripper_position_m"])
        return stamp, obs, state.get("closed_loop")
