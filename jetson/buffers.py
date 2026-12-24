"""Bounded observation history on the Jetson monotonic timeline."""
from collections import deque
import math
import threading
import time
import uuid

from dataclasses import dataclass, replace
import numpy as np
from realtime import CAMERAS, Mapping, Stamp, STEP, vector, integer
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


# B publishes raw history. Frame pairing, pose interpolation and rendering belong to A.


@dataclass(frozen=True)
class Frame:
    camera: str
    serial: int
    frame_id: int
    calib_id: str
    stamp: Stamp
    rgb: np.ndarray


class ImageBuffer:
    def __init__(self, capacity=24):
        self.lock = threading.Lock()
        self.frames = {k: deque(maxlen=capacity) for k in CAMERAS}

    @staticmethod
    def _frame(camera, serial, frame_id, calib_id, stamp, rgb):
        if rgb.dtype != np.uint8 or rgb.shape != (720, 1280, 3):
            raise ValueError("expected rectified 1280x720 RGB uint8")
        # A bytes owner also prevents consumers from re-enabling WRITEABLE.
        pixels = np.frombuffer(rgb.tobytes(), dtype=np.uint8).reshape(rgb.shape)
        return Frame(camera, serial, frame_id, calib_id, stamp, pixels)

    def push(self, camera, serial, frame_id, calib_id, stamp, rgb):
        self.publish([(camera, serial, frame_id, calib_id, stamp, rgb)])

    def publish(self, batch, clock=None):
        # Copy outside the lock. A reader must never see a partially published grab.
        items = [self._frame(*args) for args in batch]
        if len({item.camera for item in items}) != len(items):
            raise ValueError("duplicate camera")
        with self.lock:
            for item in items:
                queue = self.frames[item.camera]
                if queue and (item.frame_id <= queue[-1].frame_id
                              or item.stamp.t_sample <= queue[-1].stamp.t_sample):
                    raise ValueError("out of order frame")
            if clock:
                available = clock()
                items = [replace(item, stamp=replace(item.stamp, t_available=available))
                         for item in items]
            for item in items:
                self.frames[item.camera].append(item)

    def read(self, t0, t1):
        with self.lock:
            frames = {k: tuple(f for f in q if t0 <= f.stamp.t_sample <= t1)
                      for k, q in self.frames.items()}
        gaps = {}
        for k, group in frames.items():
            missing = [(a.frame_id, b.frame_id) for a,b in zip(group, group[1:])
                       if b.frame_id != a.frame_id+1 or b.stamp.t_sample-a.stamp.t_sample > 50_000_000]
            if not group or missing:
                gaps[k] = tuple(missing) if group else "no frames in interval"
        return frames, gaps


@dataclass(frozen=True)
class Feedback:
    state_id: str
    arm: Stamp
    grip: Stamp
    q: tuple
    dq: tuple
    q_d: tuple
    q_command: tuple
    O_T_EE: tuple
    width_m: float
    is_grasped: bool
    run_id: str
    executed_ns: int
    accepted_steps: int
    queue_version: int
    event_id: str = ""
    result: str = ""
    fault: str = ""
    snapshot: object = None
    receipts: tuple = ()

    @property
    def gripper_position_m(self):
        return self.width_m / 2

    @classmethod
    def from_state(cls, state, available_ns):
        from realtime import unpack
        def stamp(key):
            raw = state[key]
            return Stamp(raw, "panda:"+key, state.get("mapping_version",1), state.get("clock_error_ns", 0), raw, available_ns)
        if not state["progress_valid"]:
            raise ValueError("inconsistent arm/progress snapshot")
        pose = state["O_T_EE"]
        if pose is None and state["feedback_source"] == "measured":
            raise ValueError("missing measured pose")
        width = state["gripper_width_m"]
        if not math.isfinite(width) or width < 0 or type(state["gripper_is_grasped"]) is not bool:
            raise ValueError("invalid gripper measurement")
        return cls(state["state_id"], stamp("arm_ns"), stamp("grip_ns"),
                   *(vector(state[k]) for k in ("q","dq","q_d","q_command")),
                   vector(pose, 16) if pose is not None else (), width, state["gripper_is_grasped"],
                   state["run_id"], integer(state["executed_ns"], "execution"),
                   integer(state["accepted_steps"], "accepted"), integer(state["queue_version"], "version"),
                   state.get("event_id", ""), state.get("result", ""),
                   "collision" if state["collision"] else "stopped" if state["stop_requested"] else "", unpack(state.get("snapshot")), unpack(state.get("receipts", [])))


STARTUP_GRIP_WAIT_NS = 10_000_000


class IdleGripStale(TimeoutError):
    """Only an empty, idle controller before the first run may wait for a new sample."""


class StateBuffer:
    def __init__(self, capacity=128, max_age_ns=100_000_000):
        self.lock = threading.Lock()
        self.samples = deque(maxlen=capacity)
        self.max_age_ns = max_age_ns

    def push(self, item):
        with self.lock:
            if self.samples and item.arm.t_sample < self.samples[-1].arm.t_sample:
                raise ValueError("out of order feedback")
            self.samples.append(item)

    def read(self, t0, t1):
        with self.lock:
            return tuple(s for s in self.samples if t0 <= s.arm.t_sample <= t1)

    def inspect_at(self, t_obs):
        """Diagnostics only. May include stale measurements. Control must use at()."""
        with self.lock:
            item = next((s for s in reversed(self.samples) if all(
                max(t.t_available, t.t_sample) <= t_obs for t in (s.arm, s.grip))), None)
        if item is None:
            return None, ("no_causal",)
        issues = []
        for name, stamp in (("arm", item.arm), ("grip", item.grip)):
            if t_obs-stamp.t_sample > self.max_age_ns:
                issues.append(name+"_stale")
            if stamp.error_ns > 5_000_000:
                issues.append(name+"_uncertain")
        return item, tuple(issues)

    def at(self, t_obs):
        item, issues = self.inspect_at(t_obs)
        if item is None:
            raise LookupError("no causal feedback")
        if issues:
            s = item.snapshot
            if (issues == ("grip_stale",) and not item.fault and not item.is_grasped
                    and not item.receipts and not item.run_id and not item.accepted_steps
                    and not item.executed_ns and s and s.state == "idle" and not s.run_id
                    and not s.events and not s.accepted_steps and not s.executed_ns):
                raise IdleGripStale("stale or uncertain feedback grip_stale")
            raise TimeoutError("stale or uncertain feedback " + ", ".join(issues))
        return item


def progress_poll_ns(executed_ns):
    """Aim the next read at a knot. Never round the reported progress."""
    remaining = STEP - executed_ns % STEP
    # Leave room for another read if the usual period would land just short.
    if 20_000_000 < remaining < 25_000_000:
        return remaining - 5_000_000
    return min(20_000_000, max(5_000_000, remaining))


class Streams:
    """Independent producers; no inference, matching or scene logic here."""
    def __init__(self, cameras, robot, mapping, serials, calib_id, clock=time.monotonic_ns, *, low_latency=False):
        self.low_latency = low_latency
        self.images, self.states = ImageBuffer(), StateBuffer()
        self.cameras, self.robot = cameras, robot
        self.mapping, self.serials, self.calib_id = mapping, serials, calib_id
        self.clock = clock
        self.stop = threading.Event()
        self.threads = []
        self.failure = None
        self.index = 0
        self.epoch_offset = clock() - time.time_ns()

    def now(self):
        return self.clock()+self.mapping.offset_ns

    def capture(self):
        pixels = self.cameras.capture_rgb()
        available = self.now()
        drift = abs(self.clock()-time.time_ns()-self.epoch_offset)
        camera_clock = Mapping(self.epoch_offset+self.mapping.offset_ns, self.mapping.version,
                               self.mapping.error_ns+drift)
        if camera_clock.error_ns > 5_000_000:
            raise ValueError("camera clock uncertainty")
        if set(pixels) != set(CAMERAS):
            raise ValueError("incomplete camera grab")
        batch = []
        for name, rgb in pixels.items():
            meta = self.cameras.last_capture_metadata[name]
            if meta["serial_number"] != self.serials[name]:
                raise ValueError("unexpected camera serial")
            stamp = camera_clock.stamp(meta["timestamp_ns"], name, available)
            batch.append((name, self.serials[name], self.index+1, self.calib_id, stamp, rgb))
        self.images.publish(batch, self.now)
        self.index += 1
        if self.low_latency and getattr(self.cameras, "streams", None):
            return 0.  # Live grab() already paces capture.

    def feedback(self):
        state = self.robot.state()
        return self.push_feedback(state, self.now())

    def push_feedback(self, state, received):
        state.update(clock_error_ns=self.mapping.error_ns, mapping_version=self.mapping.version)
        feedback = Feedback.from_state(state, received)
        self.states.push(feedback)
        if self.low_latency:
            if received-state["grip_ns"] >= 75_000_000:
                return .005
            if feedback.snapshot and feedback.snapshot.state == "active":
                return progress_poll_ns(feedback.executed_ns)/1e9

    def _run(self, read, period):
        try:
            while not self.stop.is_set():
                start = self.clock()
                override = read()
                interval = period if override is None else override
                self.stop.wait(max(0, interval - (self.clock()-start)/1e9))
        except Exception as exc:
            self.failure = exc
            self.stop.set()

    def __enter__(self):
        for args in ((self.capture, 1/30), (self.feedback, .02)):
            thread = threading.Thread(target=self._run, args=args, daemon=True)
            thread.start()
            self.threads.append(thread)
        return self

    def __exit__(self, *exc):
        self.stop.set()
        for thread in self.threads:
            thread.join(timeout=2)
