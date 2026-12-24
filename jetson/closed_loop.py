"""Safe async prefetch primitives for VLA closed-loop planning."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor, Future, wait
from .action_buffer import CommittedActions
from dataclasses import dataclass
import math
import threading
import time
from typing import Callable, Any


@dataclass(frozen=True)
class Window:
    request_id: str
    actions: list[list[float]]
    interval_s: float
    source_horizon: int


class WindowContinuity:
    """Validate that a new VLA window starts from the committed endpoint."""

    def __init__(self, position_tolerance: float = 1e-6):
        if position_tolerance < 0:
            raise ValueError("position tolerance must be nonnegative")
        self.position_tolerance = float(position_tolerance)
        self._endpoint: list[float] | None = None

    def commit(self, start: list[float], window: Window) -> None:
        if len(start) != 7 or any(not math.isfinite(value) for value in start):
            raise ValueError("window start must contain seven finite joints")
        if self._endpoint is not None and any(
            abs(a - b) > self.position_tolerance
            for a, b in zip(self._endpoint, start)
        ):
            raise ValueError("new window does not continue from the previous endpoint")
        endpoint = list(start)
        for action in window.actions:
            endpoint = [value + delta for value, delta in zip(endpoint, action[:7])]
        self._endpoint = endpoint

    @property
    def endpoint(self):
        return None if self._endpoint is None else list(self._endpoint)


class ClosedLoopPrefetch:
    """Keep at most one inference in flight and expose fail-closed semantics."""

    def __init__(self, infer_window: Callable[[], dict[str, Any]], window_steps: int):
        if not 1 <= window_steps <= 64:
            raise ValueError("window_steps must be between 1 and 64")
        self._infer_window = infer_window
        self.window_steps = window_steps
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vla-prefetch")
        self._future: Future | None = None
        self.closed = False

    def prefetch(self) -> None:
        if self.closed:
            raise RuntimeError("closed-loop prefetcher is closed")
        if self._future is not None:
            raise RuntimeError("an inference window is already in flight")
        self._future = self._executor.submit(self._infer_window)

    def take(self) -> Window:
        if self._future is None:
            raise RuntimeError("no inference window is in flight")
        reply = self._future.result()
        self._future = None
        actions = reply.get("actions")
        if not isinstance(actions, list) or not actions:
            raise ValueError("invalid prefetched VLA actions")
        selected = actions[:self.window_steps]
        if any(not isinstance(action, list) or len(action) not in (7, 8) for action in selected):
            raise ValueError("invalid prefetched VLA action dimension")
        interval = float(reply["action_interval_s"])
        return Window(
            request_id=str(reply["id"]),
            actions=selected,
            interval_s=interval,
            source_horizon=len(actions),
        )

    def cancel(self) -> None:
        if self._future is not None:
            self._future.cancel()
            self._future = None

    @property
    def is_ready(self):
        return self._future is not None and self._future.done()

    def close(self) -> None:
        self.closed = True
        self.cancel()
        self._executor.shutdown(wait=True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


class ClosedLoopSequencer:
    """Plan sequential native-horizon windows with at most one prefetch in flight."""

    def __init__(self, infer_window, start, window_steps, tolerance=1e-6):
        self.prefetcher = ClosedLoopPrefetch(infer_window, window_steps)
        self.continuity = WindowContinuity(tolerance)
        self.start = list(start)
        self._active = None

    def start_cycle(self):
        self.prefetcher.prefetch()
        self._active = self.prefetcher.take()
        self.continuity.commit(self.start, self._active)

    def next_cycle(self):
        if self._active is None:
            raise RuntimeError("closed-loop sequence has not started")
        self.prefetcher.prefetch()
        next_window = self.prefetcher.take()
        self.continuity.commit(self.continuity.endpoint, next_window)
        self._active = next_window
        return next_window

    @property
    def active(self):
        return self._active

    def close(self):
        self.prefetcher.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


class WindowQueue:
    """Bounded queue contract for an eventual C++ 1 kHz trajectory queue."""

    def __init__(self, start, *, capacity=2, tolerance=1e-6):
        if capacity < 1:
            raise ValueError("window queue capacity must be positive")
        self.capacity = int(capacity)
        self.queue = deque()
        self.continuity = WindowContinuity(tolerance)
        self.continuity._endpoint = list(start)
        self._accepted = 0
        self._completed = 0

    def append(self, window: Window) -> None:
        if len(self.queue) >= self.capacity:
            raise RuntimeError("window queue is full")
        previous = self.continuity.endpoint
        self.continuity.commit(previous, window)
        self.queue.append(window)
        self._accepted += 1

    def pop(self) -> Window:
        if not self.queue:
            raise RuntimeError("window queue underflow")
        window = self.queue.popleft()
        self._completed += 1
        return window

    @property
    def depth(self):
        return len(self.queue)

    @property
    def accepted(self):
        return self._accepted

    @property
    def completed(self):
        return self._completed


@dataclass(frozen=True)
class Prediction:
    """Absolute model targets plus the moment they were predicted for."""

    request_id: str
    targets: list[list[float]]
    interval_s: float
    observed_q: list[float]
    observed_mono: float
    # Step counters reported by the controller together with observed_q; None
    # before the first window was queued.
    executed_steps: float | None = None
    accepted_steps: int | None = None


class GripperRangeError(ValueError):
    """Finite gripper overshoot in an otherwise well-formed action array."""

    def __init__(self, values):
        bad = [i for i, g in enumerate(values) if not -1 <= g <= 1]
        first = bad[0]
        super().__init__(
            f"invalid normalized gripper command at step {first+1}: {values[first]} "
            f"invalid_steps={len(bad)}/{len(values)} raw_range=[{min(values)}, {max(values)}]"
        )


def validate_reply(reply, *, request_id, task_id, interval_s):
    """Check that a reply answers this request, in the units the executor expects."""
    if reply.get("id") != request_id:
        raise ValueError(f"VLA reply {reply.get('id')!r} does not answer request {request_id!r}")
    if reply.get("task_id") != task_id:
        raise ValueError("VLA reply belongs to a different task")
    semantics = reply.get("action_semantics")
    formats = {"joint_delta_rad": (7, "rad"),
               "joint_delta_rad_plus_gripper": (8, ["rad"] * 7 + ["normalized"])}
    if semantics not in formats or reply.get("type") != semantics:
        raise ValueError(f"unsupported VLA action semantics: {semantics!r}")
    dimension, units = formats[semantics]
    if reply.get("units") != units:
        raise ValueError(f"unexpected VLA action units: {reply.get('units')!r}")
    if reply.get("joint_order") != [f"J{index}" for index in range(1, 8)]:
        raise ValueError("unexpected VLA joint order")
    interval = reply.get("action_interval_s")
    if type(interval) not in (int, float) or not math.isclose(
            interval, interval_s, rel_tol=0.01, abs_tol=1e-6):
        raise ValueError(f"VLA action interval {interval!r} disagrees with {interval_s} s")
    actions = reply.get("actions")
    if not isinstance(actions, list) or not 1 <= len(actions) <= 64 \
            or reply.get("horizon") != len(actions):
        raise ValueError("VLA action count disagrees with its horizon")
    for action in actions:
        if not isinstance(action, list) or len(action) != dimension or not all(
                type(value) in (int, float) and math.isfinite(value) for value in action):
            raise ValueError(f"expected {dimension} finite values per VLA action")
    if dimension == 8 and any(not -1 <= row[7] <= 1 for row in actions):
        raise GripperRangeError([row[7] for row in actions])
    return actions


def targets_from_deltas(q, actions):
    """Undo the wire format: deltas are relative to the q sent with the request."""
    current, targets = list(q), []
    for action in actions:
        current = [value + delta for value, delta in zip(current, action[:7])]
        targets.append(current + list(action[7:]))
    return targets


def deltas_from_targets(start, targets):
    previous, actions = list(start), []
    for target in targets:
        actions.append([value - base for value, base in zip(target[:7], previous)]
                       + list(target[7:]))
        previous = target[:7]
    return actions


class HardwareClosedLoopRunner:
    """Schedule windows on the controller's execution timeline.

    The next observation is taken once the controller reports that the remaining
    queued motion is about as long as one observe-infer-append cycle. Targets whose
    time has passed by the handoff are dropped, the others keep their absolute value.
    The robot keeps moving in the controller while this thread waits for inference.
    """

    @staticmethod
    def from_modules(*args, **kwargs):
        """Use the task-scoped scheduler when the three A interfaces are supplied."""
        from .scheduler import Scheduler
        return Scheduler(*args, **kwargs)

    def __init__(self, infer_window: Callable[[], Prediction], append_window, status_window,
                 window_steps, windows, *, interval_s, prefetch_steps,
                 max_observation_age_s, latency_margin=1.25, poll_interval_s=0.01,
                 completion_timeout_s=180.0, clock=time.monotonic, sleep=time.sleep,
                 stop_loop=None, health_check=None):
        self.stop_loop = stop_loop
        self.health_check = health_check or (lambda: None)
        self.buffer = CommittedActions()
        self.submitting = False
        if windows < 1:
            raise ValueError("windows must be positive")
        if not 1 <= window_steps <= 64:
            raise ValueError("window_steps must be between 1 and 64")
        self.infer_window = infer_window
        self.append_window = append_window
        self.status_window = status_window
        self.window_steps = int(window_steps)
        self.windows = int(windows)
        self.interval_s = float(interval_s)
        self.prefetch_s = float(prefetch_steps) * self.interval_s
        self.max_observation_age_s = float(max_observation_age_s)
        self.latency_margin = float(latency_margin)
        self.poll_interval_s = float(poll_interval_s)
        self.completion_timeout_s = float(completion_timeout_s)
        self.clock = clock
        self.sleep = sleep
        self.latency_s = 0.0
        self.endpoint = None
        self.window_ids: list[str] = []

    @property
    def lead_s(self):
        return max(self.prefetch_s, self.latency_margin * self.latency_s)

    def _predict(self):
        started = self.clock()
        future = self.worker.submit(self.infer_window)
        while not wait([future], timeout=self.poll_interval_s).done:
            self.health_check()
            if self.window_ids:
                self._active_status()
            if self.clock() - started > self.max_observation_age_s:
                raise TimeoutError("inference watchdog expired")
        prediction = future.result()
        self.health_check()
        age = self.clock() - prediction.observed_mono
        if not 0 <= age <= self.max_observation_age_s:
            raise RuntimeError(
                f"prediction {prediction.request_id} expired: observation is {age:.3f} s old, "
                f"limit {self.max_observation_age_s:.3f} s"
            )
        return prediction, started

    def _append(self, prediction, start, skip, started):
        selected = prediction.targets[skip:skip + self.window_steps]
        if not selected:
            raise RuntimeError(
                f"prediction {prediction.request_id} has no targets left at the handoff "
                f"(skipped {skip} of {len(prediction.targets)})"
            )
        window = Window(prediction.request_id, deltas_from_targets(start, selected),
                        prediction.interval_s, len(prediction.targets))
        if window.request_id in self.window_ids or prediction.interval_s != self.interval_s:
            raise RuntimeError("duplicate window or inconsistent model timing")
        self.health_check()
        if self.clock() - prediction.observed_mono > self.max_observation_age_s:
            raise TimeoutError("observation expired before submission")
        self.submitting = True
        queued = self.append_window(window, start)
        self.buffer.commit(window, queued)
        self.submitting = False
        self.endpoint = list(queued["target_q"])
        self.window_ids.append(window.request_id)
        self.latency_s = max(self.latency_s, self.clock() - started)

    def _progress(self):
        self.health_check()
        status = self.status_window()
        if status["state"] in ("active", "completed"):
            self.buffer.update(status)
        return status

    def _active_status(self):
        status = self._progress()
        if status.get("state") != "active":
            raise RuntimeError(
                "closed-loop queue underflow: controller stopped before the next window "
                f"was appended (state={status.get('state')!r})"
            )
        return status

    def _wait_for_trigger(self):
        """Wait on executed progress; queued-but-not-moving never triggers."""
        deadline = self.clock() + self.completion_timeout_s
        while True:
            status = self._active_status()
            if (status["executed_steps"] > 0 and status["depth"] < status["capacity"]
                    and status["remaining_s"] <= self.lead_s):
                return
            if self.clock() >= deadline:
                raise TimeoutError("closed-loop execution progress watchdog expired")
            self.sleep(self.poll_interval_s)

    def run(self):
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vla-infer")
        try:
            return self._schedule()
        except BaseException as exc:
            if self.stop_loop and (self.window_ids or self.submitting):
                try:
                    if not self.stop_loop().get("stop_confirmed"):
                        raise RuntimeError("missing stop acknowledgment")
                except Exception as stop_error:
                    raise RuntimeError(f"stop unconfirmed: {stop_error}; original fault: {exc}") from exc
            raise
        finally:
            # A late HTTP response can never append a window.
            self.worker.shutdown(wait=False)

    def _schedule(self):
        prediction, started = self._predict()
        latency = self.clock() - started
        window_s = min(self.window_steps, len(prediction.targets)) * self.interval_s
        if self.windows > 1 and self.latency_margin * latency >= window_s:
            raise RuntimeError(
                f"inference latency {latency:.3f} s cannot keep up with a {window_s:.3f} s "
                "window; no motion was sent"
            )
        self._append(prediction, prediction.observed_q, 0, started)
        while len(self.window_ids) < self.windows:
            self._wait_for_trigger()
            prediction, started = self._predict()
            if prediction.executed_steps is None or prediction.accepted_steps is None:
                raise RuntimeError("prediction carries no execution progress")
            status = self._active_status()
            if (status["accepted_steps"] != prediction.accepted_steps
                    or status["accepted_windows"] != len(self.window_ids)):
                raise RuntimeError("queued trajectory changed after the observation")
            if status["depth"] >= status["capacity"]:
                raise RuntimeError("closed-loop queue is full at the handoff")
            # Target i is due i + 1 steps after the observation; the first appended
            # segment ends one step after everything already accepted.
            skip = max(0, round(prediction.accepted_steps - prediction.executed_steps))
            self._append(prediction, self.endpoint, skip, started)
        return self._wait_for_completion()

    def _wait_for_completion(self):
        deadline = self.clock() + self.completion_timeout_s
        while True:
            status = self._progress()
            state = status.get("state")
            if state == "completed":
                if self.buffer.pending or status["completed_window_ids"] != self.window_ids:
                    raise RuntimeError(
                        "controller did not execute every accepted window: "
                        f"{status['completed_window_ids']} of {self.window_ids}"
                    )
                return len(self.window_ids)
            if state != "active":
                raise RuntimeError(f"closed loop stopped unexpectedly: {state}")
            if self.clock() >= deadline:
                raise TimeoutError("closed-loop completion watchdog expired")
            self.sleep(self.poll_interval_s)


class SimulatorConsumer:
    """Play the role of the realtime thread for the mock-only C++ simulator."""

    def __init__(self, next_segment, status_window, *, poll_interval_s=0.002):
        self.next_segment = next_segment
        self.status_window = status_window
        self.poll_interval_s = poll_interval_s
        self.error: Exception | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="sim-consume", daemon=True)

    def _run(self):
        try:
            while not self._stop.is_set():
                if self.status_window()["state"] == "active":
                    self.next_segment()
                else:
                    self._stop.wait(self.poll_interval_s)
        except Exception as exc:
            self.error = exc

    def status(self):
        if self.error is not None:
            raise RuntimeError(f"simulator consumer failed: {self.error}") from self.error
        return self.status_window()

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._stop.set()
        self._thread.join()
