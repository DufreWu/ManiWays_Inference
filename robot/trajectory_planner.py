"""Offline-safe time scaling and 1 kHz sampling for a 7-DOF action chunk.

Interior knots share velocity and acceleration. Each window starts and ends
at rest, so a missing successor leaves a stationary endpoint.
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


def _native_curve(origin, goals, interval_s):
    """Unchecked quintic for validated knots, before any timing decision."""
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
    return PlannedTrajectory(
        origin, goals.copy(), durations, starts, float(durations.sum()),
        velocities, accelerations,
    )


def plan_chunk(
    start: Sequence[float],
    targets: Sequence[Sequence[float]],
    *,
    interval_s: float,
    velocity_limit_rad_s: float,
    acceleration_limit_rad_s2: float,
    low: Sequence[float],
    high: Sequence[float],
    preserve_timing: bool = False,
) -> PlannedTrajectory:
    """Construct a quintic curve through the supplied targets.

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

    candidate = _native_curve(origin, goals, interval_s)
    durations, starts = candidate.segment_duration_s, candidate.start_time_s
    velocities, accelerations = candidate.knot_velocity, candidate.knot_acceleration
    times, _, speed, accel = sample_curve(candidate)
    def peak(values, offset=0, stop=None):
        region = values[offset:stop]
        i, j = np.unravel_index(region.argmax(), region.shape)
        i += offset
        return float(values[i, j]), (times[i], j)

    max_velocity, velocity_at = peak(speed)
    max_acceleration, acceleration_at = peak(accel)
    time_scale = max(
        1.0,
        max_velocity / (0.98 * velocity_limit_rad_s),
        math.sqrt(max_acceleration / (0.98 * acceleration_limit_rad_s2)),
    )
    if time_scale > 1.0 and preserve_timing:
        def location(peak):
            t, joint = peak
            step = int(np.searchsorted(starts, t, side="right"))
            return f"step={step} J{joint + 1} t={t:.3f}s"

        later = ""
        if len(goals) > 1:
            offset = int(np.searchsorted(times, interval_s))
            later_speed, later_speed_at = peak(speed, offset)
            later_accel, later_accel_at = peak(accel, offset)
            later = (
                f". Steps 2-{len(goals)} on original curve: "
                f"velocity={later_speed:.6f} rad/s ({location(later_speed_at)}), "
                f"acceleration={later_accel:.6f} rad/s^2 ({location(later_accel_at)})"
            )
        # Endpoint derivative constraints affect neighboring knots. Inspect
        # sections of this same curve without fitting new stops at each cut.
        if len(goals) > 6 and interval_s >= .001:
            for first, last in ((1, 3), (4, len(goals)-3), (len(goals)-2, len(goals))):
                begin = np.searchsorted(times, starts[first-1])
                end = np.searchsorted(times, starts[last]) if last < len(goals) else len(times)
                v, v_at = peak(speed, begin, end)
                a, a_at = peak(accel, begin, end)
                later += (f". Steps {first}-{last}: v={v:.6f} rad/s ({location(v_at)}), "
                          f"a={a:.6f} rad/s^2 ({location(a_at)})")
        raise ValueError(
            "model action timing is dynamically infeasible at the configured "
            f"{interval_s:.6f} s interval; time scaling is disabled for model execution. "
            f"Sampled peak / planning threshold: velocity={max_velocity:.6f} / "
            f"{0.98 * velocity_limit_rad_s:.6f} rad/s ({location(velocity_at)}), "
            f"acceleration={max_acceleration:.6f} / "
            f"{0.98 * acceleration_limit_rad_s2:.6f} rad/s^2 ({location(acceleration_at)}){later}"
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


def sample_curve(plan, period_s=0.001):
    """Vectorized equivalent of sample() on the controller grid, including the end."""
    if not math.isfinite(period_s) or period_s <= 0:
        raise ValueError("invalid sampling period")
    count = int(math.ceil(plan.duration_s / period_s))
    if count > 120001:
        raise ValueError("trajectory exceeds sampling budget")
    times = np.minimum(np.arange(count + 1) * period_s, plan.duration_s)
    i = np.searchsorted(plan.start_time_s, times, side="right") - 1
    dt = plan.segment_duration_s[i, None]
    u = np.clip((times - plan.start_time_s[i])[:, None] / dt, 0, 1)
    start = np.vstack((plan.start, plan.targets))[i]
    delta = plan.targets[i] - start
    v = plan.knot_velocity
    a = plan.knot_acceleration
    if v is None:
        v = a = np.zeros((len(plan.targets)+1, 7))
    v0, v1 = v[i]*dt, v[i+1]*dt
    a0, a1 = a[i]*dt**2, a[i+1]*dt**2
    c3 = 10*delta - 6*v0 - 4*v1 - 1.5*a0 + .5*a1
    c4 = -15*delta + 8*v0 + 7*v1 + 1.5*a0 - a1
    c5 = 6*delta - 3*v0 - 3*v1 - .5*a0 + .5*a1
    q = start + u*(v0 + u*(.5*a0 + u*(c3 + u*(c4 + u*c5))))
    dq = (v0 + u*(a0 + u*(3*c3 + u*(4*c4 + u*5*c5)))) / dt
    ddq = (a0 + u*(6*c3 + u*(12*c4 + u*20*c5))) / dt**2
    if not all(np.isfinite(x).all() for x in (q, dq, ddq)):
        raise ValueError("nonfinite trajectory sample")
    return times, q, abs(dq), abs(ddq)


def position_extrema(trajectory: PlannedTrajectory) -> tuple[np.ndarray, np.ndarray]:
    """Exact per-joint minimum and maximum of the quintic curve, not just its knots."""
    knots = np.vstack((trajectory.start, trajectory.targets))
    minimum, maximum = knots.min(axis=0), knots.max(axis=0)
    if trajectory.knot_velocity is None:
        return minimum, maximum  # rest-to-rest segments are monotonic
    duration = trajectory.segment_duration_s[:, None]
    v0 = trajectory.knot_velocity[:-1] * duration
    v1 = trajectory.knot_velocity[1:] * duration
    a0 = trajectory.knot_acceleration[:-1] * duration**2
    a1 = trajectory.knot_acceleration[1:] * duration**2
    delta = np.diff(knots, axis=0)
    coefficients = np.stack((
        6.0 * delta - 3.0 * (v0 + v1) - 0.5 * (a0 - a1),
        -15.0 * delta + 8.0 * v0 + 7.0 * v1 + 1.5 * a0 - a1,
        10.0 * delta - 6.0 * v0 - 4.0 * v1 - 1.5 * a0 + 0.5 * a1,
        0.5 * a0,
        v0,
        knots[:-1],
    ), axis=-1)
    for joint in range(knots.shape[1]):
        for polynomial in coefficients[:, joint]:
            roots = np.roots(np.polyder(polynomial))
            # Keep nearly real roots: a spurious sample is still on the curve.
            phases = roots.real[np.abs(roots.imag) < 1e-6]
            phases = phases[(phases > 0.0) & (phases < 1.0)]
            if len(phases):
                values = np.polyval(polynomial, phases)
                minimum[joint] = min(minimum[joint], values.min())
                maximum[joint] = max(maximum[joint], values.max())
    return minimum, maximum


def validate_trajectory(
    trajectory: PlannedTrajectory,
    *,
    velocity_limit_rad_s: float,
    acceleration_limit_rad_s2: float,
    low: Sequence[float] | None = None,
    high: Sequence[float] | None = None,
    period_s: float = 0.001,
) -> None:
    """Check the interpolated curve, including positions between the targets."""
    if (low is None) != (high is None):
        raise ValueError("low and high must be given together")
    if low is not None and high is not None:
        minimum, maximum = position_extrema(trajectory)
        outside = np.flatnonzero((minimum < np.asarray(low)) | (maximum > np.asarray(high)))
        if len(outside):
            joint = int(outside[0])
            raise ValueError(
                "interpolated trajectory is outside joint limits: "
                f"J{joint + 1} spans [{minimum[joint]:.9f}, {maximum[joint]:.9f}] "
                f"range=[{low[joint]:.6f}, {high[joint]:.6f}]"
            )
    if period_s <= 0 or not math.isfinite(period_s):
        raise ValueError("period_s must be finite and positive")
    if trajectory.duration_s == 0:
        return
    _, _, speed, acceleration = sample_curve(trajectory, period_s)
    if speed.max() > velocity_limit_rad_s + 1e-9:
        raise ValueError("planned trajectory exceeds velocity limit")
    if acceleration.max() > acceleration_limit_rad_s2 + 1e-7:
        raise ValueError("planned trajectory exceeds acceleration limit")


def absolute_targets(start: Iterable[float], deltas: Iterable[Iterable[float]]) -> np.ndarray:
    """Accumulate consecutive model deltas into absolute target positions."""
    q = np.asarray(list(start), dtype=np.float64)
    values = []
    for delta in deltas:
        q = q + np.asarray(list(delta), dtype=np.float64)
        values.append(q.copy())
    return np.asarray(values, dtype=np.float64)


def check_stop_and_jerk(plan, limit, *, inherited=None):
    """Check both sides of each knot and the interior vertex of quadratic jerk."""
    v, a = plan.knot_velocity, plan.knot_acceleration
    if not all(np.isfinite(x).all() for x in (v, a, plan.segment_duration_s)):
        raise ValueError("nonfinite trajectory derivatives")
    if inherited is not None:
        if (not np.array_equal(plan.start,inherited.q) or not np.array_equal(v[0],inherited.dq)
                or not np.array_equal(a[0],inherited.ddq)):
            raise ValueError("discontinuous approved handoff")
    elif np.any(v[0]) or np.any(a[0]):
        raise ValueError("initial window must start at rest")
    if np.any(v[-1]) or np.any(a[-1]):
        raise ValueError("trajectory must finish at rest")
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError("invalid jerk limit")
    dt = plan.segment_duration_s[:, None]
    delta = np.diff(np.vstack((plan.start, plan.targets)), axis=0)
    v0, v1 = v[:-1] * dt, v[1:] * dt
    a0, a1 = a[:-1] * dt**2, a[1:] * dt**2
    c = 6 * (10*delta - 6*v0 - 4*v1 - 1.5*a0 + 0.5*a1)
    b = 24 * (-15*delta + 8*v0 + 7*v1 + 1.5*a0 - a1)
    a = 60 * (6*delta - 3*v0 - 3*v1 - 0.5*a0 + 0.5*a1)
    u = np.clip(np.divide(-b, 2*a, out=np.zeros_like(b), where=a != 0), 0, 1)
    peak = np.maximum.reduce([abs(c), abs(a+b+c), abs((a*u+b)*u+c)]) / dt**3
    if not np.isfinite(peak).all() or peak.max() > limit:
        i, j = np.unravel_index(peak.argmax(), peak.shape)
        raise ValueError(f"jerk limit exceeded step={i+1} J{j+1} peak={peak[i,j]:.6f} rad/s^3")
