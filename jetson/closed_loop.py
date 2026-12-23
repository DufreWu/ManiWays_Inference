"""Safe async prefetch primitives for VLA closed-loop planning."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor, Future
from dataclasses import dataclass
import math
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
            endpoint = [value + delta for value, delta in zip(endpoint, action)]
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
        if any(not isinstance(action, list) or len(action) != 7 for action in selected):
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
    """Plan sequential 20-step windows with at most one prefetch in flight."""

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


class ClosedLoopSimulatorRunner:
    """Prefetch the next VLA window while a simulator consumes the active one."""

    def __init__(self, infer_window, append_window, consume_window,
                 start, window_steps, windows, capacity=2, tolerance=1e-6):
        if windows < 1:
            raise ValueError("windows must be positive")
        self.prefetcher = ClosedLoopPrefetch(infer_window, window_steps)
        self.queue = WindowQueue(start, capacity=capacity, tolerance=tolerance)
        self.append_window = append_window
        self.consume_window = consume_window
        self.windows = int(windows)

    def run(self):
        try:
            self.prefetcher.prefetch()
            active = self.prefetcher.take()
            self.queue.append(active)
            self.append_window(active)
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="sim-consume") as consumer:
                for index in range(self.windows):
                    if index + 1 >= self.windows:
                        self.consume_window(active)
                        self.queue.pop()
                        break
                    consumed = consumer.submit(self.consume_window, active)
                    self.prefetcher.prefetch()
                    following = self.prefetcher.take()
                    if consumed.done():
                        raise RuntimeError(
                            "closed-loop queue underflow: next window was not ready "
                            "before active window completed"
                        )
                    self.queue.append(following)
                    self.append_window(following)
                    consumed.result()
                    self.queue.pop()
                    active = following
            if self.queue.depth != 0:
                raise RuntimeError("closed-loop simulator queue did not drain")
            return self.queue.completed
        finally:
            self.prefetcher.cancel()

    def close(self):
        self.prefetcher.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


class HardwareClosedLoopRunner:
    """Fail-closed orchestration for the C++ libfranka realtime queue."""

    def __init__(self, infer_window, append_window, status_window,
                 start, window_steps, windows, *, poll_interval_s=0.01,
                 completion_timeout_s=180.0):
        if windows < 1:
            raise ValueError("windows must be positive")
        self.prefetcher = ClosedLoopPrefetch(infer_window, window_steps)
        self.continuity = WindowContinuity(1e-6)
        self.start = list(start)
        self.append_window = append_window
        self.status_window = status_window
        self.windows = int(windows)
        self.poll_interval_s = float(poll_interval_s)
        self.completion_timeout_s = float(completion_timeout_s)

    def run(self):
        self.prefetcher.prefetch()
        active = self.prefetcher.take()
        self.continuity.commit(self.start, active)
        self.append_window(active)
        accepted = 1
        while accepted < self.windows:
            self.prefetcher.prefetch()
            following = self.prefetcher.take()
            status = self.status_window()
            if status.get("state") != "active":
                raise RuntimeError(
                    "hardware closed-loop queue underflow: controller stopped before append"
                )
            self.continuity.commit(self.continuity.endpoint, following)
            self.append_window(following)
            active = following
            accepted += 1
        deadline = time.monotonic() + self.completion_timeout_s
        while True:
            status = self.status_window()
            state = status.get("state")
            if state == "completed":
                return accepted
            if state != "active":
                raise RuntimeError(f"hardware closed-loop stopped unexpectedly: {state}")
            if time.monotonic() >= deadline:
                raise TimeoutError("hardware closed-loop completion watchdog expired")
            time.sleep(self.poll_interval_s)

    def close(self):
        self.prefetcher.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
