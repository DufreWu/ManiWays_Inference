import unittest

import numpy as np

from robot.trajectory_planner import absolute_targets, plan_chunk, position_extrema, validate_trajectory


class TrajectoryPlannerTest(unittest.TestCase):
    LOW = np.full(7, -1.0)
    HIGH = np.full(7, 1.0)

    def test_large_target_is_time_scaled_without_clipping(self):
        start = np.zeros(7)
        targets = np.array([[0.35, 0, 0, 0, 0, 0, 0]])
        trajectory = plan_chunk(
            start,
            targets,
            interval_s=0.05,
            velocity_limit_rad_s=0.9,
            acceleration_limit_rad_s2=0.9,
            low=self.LOW,
            high=self.HIGH,
        )
        self.assertGreater(trajectory.duration_s, 0.05)
        np.testing.assert_allclose(trajectory.targets[-1], targets[-1])
        validate_trajectory(
            trajectory,
            velocity_limit_rad_s=0.9,
            acceleration_limit_rad_s2=0.9,
        )
        final, final_velocity, final_acceleration = trajectory.sample(trajectory.duration_s)
        np.testing.assert_allclose(final, targets[-1])
        np.testing.assert_allclose(final_velocity, 0, atol=1e-12)
        np.testing.assert_allclose(final_acceleration, 0, atol=1e-12)

    def test_native_timing_rejects_required_time_scaling(self):
        with self.assertRaisesRegex(ValueError, "timing is dynamically infeasible"):
            plan_chunk(
                np.zeros(7),
                [[0.35, 0, 0, 0, 0, 0, 0]],
                interval_s=0.05,
                velocity_limit_rad_s=0.9,
                acceleration_limit_rad_s2=0.9,
                low=self.LOW,
                high=self.HIGH,
                preserve_timing=True,
            )

    def test_chunk_targets_and_absolute_delta_conversion(self):
        start = np.arange(7, dtype=float) * 0.01
        deltas = np.array([[0.01] * 7, [0.02] * 7, [-0.01] * 7])
        targets = absolute_targets(start, deltas)
        trajectory = plan_chunk(
            start,
            targets,
            interval_s=0.05,
            velocity_limit_rad_s=0.9,
            acceleration_limit_rad_s2=0.9,
            low=np.full(7, -1.0),
            high=np.full(7, 1.0),
        )
        validate_trajectory(
            trajectory,
            velocity_limit_rad_s=0.9,
            acceleration_limit_rad_s2=0.9,
        )
        for index, target in enumerate(targets):
            position, velocity, acceleration = trajectory.sample(
                trajectory.start_time_s[index] + trajectory.segment_duration_s[index]
            )
            np.testing.assert_allclose(position, target)
            np.testing.assert_allclose(velocity, trajectory.knot_velocity[index + 1], atol=1e-12)
            np.testing.assert_allclose(acceleration, trajectory.knot_acceleration[index + 1], atol=1e-9)
        _, final_velocity, final_acceleration = trajectory.sample(trajectory.duration_s)
        np.testing.assert_allclose(final_velocity, 0, atol=1e-12)
        np.testing.assert_allclose(final_acceleration, 0, atol=1e-9)

    def test_chunk_uses_continuous_knot_velocity(self):
        start = np.zeros(7)
        targets = np.array([
            [0.03, 0, 0, 0, 0, 0, 0],
            [0.06, 0, 0, 0, 0, 0, 0],
            [0.09, 0, 0, 0, 0, 0, 0],
        ])
        trajectory = plan_chunk(
            start,
            targets,
            interval_s=0.05,
            velocity_limit_rad_s=0.9,
            acceleration_limit_rad_s2=0.9,
            low=self.LOW,
            high=self.HIGH,
        )
        knot_time = trajectory.segment_duration_s[0]
        _, before, _ = trajectory.sample(knot_time - 1e-8)
        _, after, _ = trajectory.sample(knot_time + 1e-8)
        np.testing.assert_allclose(before, after, atol=2e-5)
        self.assertGreater(float(np.abs(after).max()), 0.0)
        self.assertLess(trajectory.duration_s, 1.2)
        validate_trajectory(
            trajectory,
            velocity_limit_rad_s=0.9,
            acceleration_limit_rad_s2=0.9,
        )

    def test_rejects_interpolation_overshoot_between_legal_targets(self):
        targets = np.zeros((4, 7))
        targets[:, 0] = [0.96, 1.0, 1.0, 0.96]
        limits = dict(velocity_limit_rad_s=0.9, acceleration_limit_rad_s2=0.9)
        trajectory = plan_chunk(
            [0.92] + [0.0] * 6, targets, interval_s=0.05, low=self.LOW, high=self.HIGH, **limits)
        self.assertLessEqual(trajectory.targets.max(), 1.0)
        _, maximum = position_extrema(trajectory)
        dense = max(trajectory.sample(time)[0][0]
                    for time in np.linspace(0, trajectory.duration_s, 5001))
        self.assertGreater(dense, 1.0)
        self.assertGreaterEqual(maximum[0], dense)
        self.assertAlmostEqual(maximum[0], dense, places=7)
        with self.assertRaisesRegex(ValueError, "interpolated trajectory is outside"):
            validate_trajectory(trajectory, low=self.LOW, high=self.HIGH, **limits)

    def test_rejects_nonfinite_and_out_of_range_targets(self):
        with self.assertRaises(ValueError):
            plan_chunk(
                np.zeros(7),
                [[0, 0, float("nan"), 0, 0, 0, 0]],
                interval_s=0.05,
                velocity_limit_rad_s=0.9,
                acceleration_limit_rad_s2=0.9,
                low=self.LOW,
                high=self.HIGH,
            )
        with self.assertRaises(ValueError):
            plan_chunk(
                np.zeros(7),
                [[1.01, 0, 0, 0, 0, 0, 0]],
                interval_s=0.05,
                velocity_limit_rad_s=0.9,
                acceleration_limit_rad_s2=0.9,
                low=self.LOW,
                high=self.HIGH,
            )


if __name__ == "__main__":
    unittest.main()
