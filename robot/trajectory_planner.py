"""Offline-safe time scaling and 1 kHz sampling for a 7-DOF action chunk.

The planner deliberately stops at every supplied 20 Hz target. This conservative
first integration keeps velocity and acceleration constraints explicit; it does
not yet replace the robot server's one-action HTTP execution path.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

import numpy as np


_QUINTIC_ACCELERATION_PEAK = 10.0 / math.sqrt(3.0)
_QUINTIC_VELOCITY_PEAK = 1.875


@dataclass(frozen=True)
class PlannedTrajectory:
    start: np.ndarray
    targets: np.ndarray
    segment_duration_s: np.ndarray
    start_time_s: np.ndarray
    duration_s: float
    knot_velocity: np.ndarray | None = None
    knot_acceleration: np.ndarray | None = None

    def sample(self, time_s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return position, velocity and acceleration at an arbitrary time."""
        if not math.isfinite(time_s) or time_s < 0 or time_s > self.duration_s:
            raise ValueError("sample time must be finite and inside the trajectory")
        if not len(self.targets):
            position = self.start.copy()
            return position, np.zeros(7), np.zeros(7)
        if time_s == self.duration_s:
            index = len(self.targets) - 1
        else:
            index = int(np.searchsorted(self.start_time_s, time_s, side="right") - 1)
            index = max(0, min(index, len(self.targets) - 1))
        duration = float(self.segment_duration_s[index])
        elapsed = time_s - float(self.start_time_s[index])
        phase = min(max(elapsed / duration, 0.0), 1.0)
        origin = self.start if index == 0 else self.targets[index - 1]
        target = self.targets[index]
        if self.knot_velocity is None:
            delta = target - origin
            blend = phase**3 * (10.0 + phase * (-15.0 + 6.0 * phase))
            velocity_blend = 30.0 * phase**2 * (1.0 - phase) ** 2
            acceleration_blend = 60.0 * phase * (1.0 - phase) * (1.0 - 2.0 * phase)
            return (origin + blend * delta, velocity_blend * delta / duration,
                    acceleration_blend * delta / (duration * duration))

        start_velocity = self.knot_velocity[index]
        end_velocity = self.knot_velocity[index + 1]
        start_acceleration = self.knot_acceleration[index]
        end_acceleration = self.knot_acceleration[index + 1]
        delta = target - origin
        d2 = duration * duration
        c0 = origin
        c1 = duration * start_velocity
        c2 = 0.5 * d2 * start_acceleration
        c3 = (10.0 * delta - (6.0 * start_velocity + 4.0 * end_velocity) * duration
              + (-1.5 * start_acceleration + 0.5 * end_acceleration) * d2)
        c4 = (-15.0 * delta + (8.0 * start_velocity + 7.0 * end_velocity) * duration
              + (1.5 * start_acceleration - end_acceleration) * d2)
        c5 = (6.0 * delta - 3.0 * (start_velocity + end_velocity) * duration
              - 0.5 * (start_acceleration - end_acceleration) * d2)
        phase2, phase3, phase4 = phase**2, phase**3, phase**4
        position = c0 + c1 * phase + c2 * phase2 + c3 * phase3 + c4 * phase4 + c5 * phase**5
        velocity = (c1 + 2.0 * c2 * phase + 3.0 * c3 * phase2
                    + 4.0 * c4 * phase3 + 5.0 * c5 * phase4) / duration
        acceleration = (2.0 * c2 + 6.0 * c3 * phase + 12.0 * c4 * phase2
                        + 20.0 * c5 * phase3) / d2
        return position, velocity, acceleration


def plan_chunk(
    start: Sequence[float],
    targets: Sequence[Sequence[float]],
    *,
    interval_s: float,
    velocity_limit_rad_s: float,
    acceleration_limit_rad_s2: float,
    low: Sequence[float],
    high: Sequence[float],
) -> PlannedTrajectory:
    """Time-scale a target chunk with conservative zero-velocity knots.

    Every target remains unchanged. Segment duration is extended only when the
    minimum-jerk velocity or acceleration peak would exceed a configured limit.
    """
    origin = np.asarray(start, dtype=np.float64)
    goals = np.asarray(targets, dtype=np.float64)
    lower = np.asarray(low, dtype=np.float64)
    upper = np.asarray(high, dtype=np.float64)
    if origin.shape != (7,) or lower.shape != (7,) or upper.shape != (7,):
        raise ValueError("start, low and high must each contain seven joints")
    if goals.ndim != 2 or goals.shape[1] != 7 or len(goals) == 0:
        raise ValueError("targets must be a nonempty sequence of seven-joint targets")
    if not all(np.isfinite(value).all() for value in (origin, goals, lower, upper)):
        raise ValueError("trajectory inputs must be finite")
    if interval_s <= 0 or not math.isfinite(interval_s):
        raise ValueError("interval_s must be finite and positive")
    if velocity_limit_rad_s <= 0 or not math.isfinite(velocity_limit_rad_s):
        raise ValueError("velocity limit must be finite and positive")
    if acceleration_limit_rad_s2 <= 0 or not math.isfinite(acceleration_limit_rad_s2):
        raise ValueError("acceleration limit must be finite and positive")
    if (lower >= upper).any():
        raise ValueError("joint lower bounds must be below upper bounds")
    if (origin < lower).any() or (origin > upper).any():
        raise ValueError("trajectory start is outside joint limits")
    outside = np.argwhere((goals < lower) | (goals > upper))
    if len(outside):
        step_index, joint_index = map(int, outside[0])
        raise ValueError(
            "trajectory target is outside joint limits: "
            f"step={step_index + 1} J{joint_index + 1}={goals[step_index, joint_index]:.9f} "
            f"range=[{lower[joint_index]:.6f}, {upper[joint_index]:.6f}]"
        )

    previous = np.vstack((origin, goals[:-1]))
    deltas = np.abs(goals - previous)
    durations = np.full(len(goals), float(interval_s), dtype=np.float64)
    knots = np.vstack((origin, goals))
    velocities = np.zeros_like(knots)
    for index in range(1, len(knots) - 1):
        left = durations[index - 1]
        right = durations[index]
        velocities[index] = (knots[index + 1] - knots[index - 1]) / (left + right)
    accelerations = np.zeros_like(knots)
    for index in range(1, len(knots) - 1):
        left = durations[index - 1]
        right = durations[index]
        accelerations[index] = (velocities[index + 1] - velocities[index - 1]) / (left + right)
    starts = np.concatenate(([0.0], np.cumsum(durations)[:-1]))
    candidate = PlannedTrajectory(
        origin, goals.copy(), durations, starts, float(durations.sum()),
        velocities, accelerations,
    )
    max_velocity = 0.0
    max_acceleration = 0.0
    sample_count = max(1, int(math.ceil(candidate.duration_s / 0.001)))
    for index in range(sample_count + 1):
        _, velocity, acceleration = candidate.sample(min(index * 0.001, candidate.duration_s))
        max_velocity = max(max_velocity, float(np.max(np.abs(velocity))))
        max_acceleration = max(max_acceleration, float(np.max(np.abs(acceleration))))
    time_scale = max(
        1.0,
        max_velocity / (0.98 * velocity_limit_rad_s),
        math.sqrt(max_acceleration / (0.98 * acceleration_limit_rad_s2)),
    )
    if time_scale > 1.0:
        durations = durations * time_scale
        velocities = velocities / time_scale
        accelerations = accelerations / (time_scale * time_scale)
        starts = np.concatenate(([0.0], np.cumsum(durations)[:-1]))
    return PlannedTrajectory(
        origin, goals.copy(), durations, starts, float(durations.sum()),
        velocities, accelerations,
    )


def validate_trajectory(
    trajectory: PlannedTrajectory,
    *,
    velocity_limit_rad_s: float,
    acceleration_limit_rad_s2: float,
    period_s: float = 0.001,
) -> None:
    """Sample the trajectory at 1 kHz and reject limit violations."""
    if period_s <= 0 or not math.isfinite(period_s):
        raise ValueError("period_s must be finite and positive")
    if trajectory.duration_s == 0:
        return
    count = int(math.ceil(trajectory.duration_s / period_s))
    for index in range(count + 1):
        _, velocity, acceleration = trajectory.sample(min(index * period_s, trajectory.duration_s))
        if np.abs(velocity).max() > velocity_limit_rad_s + 1e-9:
            raise ValueError("planned trajectory exceeds velocity limit")
        if np.abs(acceleration).max() > acceleration_limit_rad_s2 + 1e-7:
            raise ValueError("planned trajectory exceeds acceleration limit")


def absolute_targets(start: Iterable[float], deltas: Iterable[Iterable[float]]) -> np.ndarray:
    """Accumulate consecutive model deltas into absolute target positions."""
    q = np.asarray(list(start), dtype=np.float64)
    values = []
    for delta in deltas:
        q = q + np.asarray(list(delta), dtype=np.float64)
        values.append(q.copy())
    return np.asarray(values, dtype=np.float64)
