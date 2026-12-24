import threading
import time
import unittest

from jetson.closed_loop import ClosedLoopPrefetch, WindowContinuity, ClosedLoopSequencer, WindowQueue
from jetson.closed_loop import (
    HardwareClosedLoopRunner, Prediction, Window, targets_from_deltas, validate_reply,
)


class SimulatedRobot:
    """Controller stand-in on a manual clock; inference advances the same clock."""

    capacity = 2

    def __init__(self, latencies, *, stalled_until=0.0, q_offset=0.0):
        self.now = 0.0
        self.latencies = iter(latencies)
        self.stalled_until = stalled_until
        self.q_offset = q_offset  # measured q minus commanded position
        self.windows = []         # (id, steps, targets)
        self.predictions = []
        self.appended_at = []

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.now += max(seconds, 1e-3)

    @property
    def accepted_steps(self):
        return sum(steps for _, steps, _ in self.windows)

    @property
    def executed_steps(self):
        if not self.windows:
            return 0.0
        started = max(self.appended_at[0], self.stalled_until)
        return min(max(0.0, (self.now - started) / 0.05), float(self.accepted_steps))

    def status(self):
        executed, end, done = self.executed_steps, 0, []
        for window_id, steps, _ in self.windows:
            end += steps
            if executed >= end - 1e-9:
                done.append(window_id)
        state = "active" if len(done) < len(self.windows) else "completed"
        return {"state": state, "depth": len(self.windows) - len(done),
                "capacity": self.capacity, "accepted_windows": len(self.windows),
                "accepted_steps": self.accepted_steps, "executed_steps": executed,
                "remaining_s": (self.accepted_steps - executed) * 0.05,
                "completed_window_ids": done}

    def infer(self):
        executed, accepted = self.executed_steps, self.accepted_steps
        q = [self.q_offset + 0.001 * executed] * 7
        # The policy commands a fixed ramp in time: step n ends at 0.001 * n.
        targets = [[0.001 * (executed + index + 1)] * 7 for index in range(64)]
        prediction = Prediction(
            f"request-{len(self.predictions)}", targets, 0.05, q, self.now,
            executed if self.windows else None, accepted if self.windows else None)
        self.predictions.append(prediction)
        self.now += next(self.latencies)
        return prediction

    def append(self, window, start):
        if self.windows and self.status()["state"] != "active":
            raise RuntimeError("closed")
        targets = targets_from_deltas(start, window.actions)
        self.windows.append((window.request_id, len(targets), targets))
        self.appended_at.append(self.now)
        return {"target_q": targets[-1]}

    def runner(self, steps, windows, **options):
        return HardwareClosedLoopRunner(
            self.infer, self.append, self.status, steps, windows,
            **{"interval_s": 0.05, "prefetch_steps": 5, "max_observation_age_s": 2.0,
               "poll_interval_s": 0.005, "clock": self.clock, "sleep": self.sleep, **options})


class ExecutionTimelineTest(unittest.TestCase):
    def test_second_observation_waits_for_executed_progress(self):
        robot = SimulatedRobot([0.1, 0.1, 0.1], stalled_until=3.0)
        self.assertEqual(robot.runner(20, 3).run(), 3)
        second = robot.predictions[1]
        # Nothing moves before t=3 s; the trigger is 0.25 s before the queue ends.
        self.assertGreaterEqual(second.observed_mono, 3.0 + 0.75 - 1e-6)
        self.assertGreater(second.observed_q[0], 0.0)
        self.assertEqual([window[0] for window in robot.windows],
                         ["request-0", "request-1", "request-2"])

    def test_targets_stay_absolute_when_tail_differs_from_measured_q(self):
        robot = SimulatedRobot([0.1] * 3, q_offset=0.004)
        robot.runner(20, 3).run()
        step = 0
        for _, _, targets in robot.windows:
            for target in targets:
                step += 1
                # Within the rounding of one observation to a whole step.
                self.assertAlmostEqual(target[0], 0.001 * step, delta=0.00051)

    def test_full_horizon_window_drops_targets_already_elapsed(self):
        robot = SimulatedRobot([0.1, 0.1])
        robot.runner(64, 2).run()
        self.assertEqual([steps for _, steps, _ in robot.windows], [64, 59])

    def test_lead_follows_measured_latency(self):
        robot = SimulatedRobot([0.6, 0.6])
        robot.runner(20, 2).run()
        self.assertLessEqual(robot.predictions[1].observed_mono, 0.6 + 1.0 - 0.6)

    def test_slow_inference_is_refused_before_any_motion(self):
        robot = SimulatedRobot([1.0])
        with self.assertRaisesRegex(RuntimeError, "no motion was sent"):
            robot.runner(20, 2).run()
        self.assertEqual(robot.windows, [])

    def test_late_result_is_not_appended(self):
        robot = SimulatedRobot([0.1, 1.5])
        with self.assertRaisesRegex(RuntimeError, "underflow"):
            robot.runner(20, 2).run()
        self.assertEqual(len(robot.windows), 1)

    def test_expired_observation_is_not_executed(self):
        robot = SimulatedRobot([2.5])
        with self.assertRaisesRegex(RuntimeError, "expired"):
            robot.runner(20, 1).run()
        self.assertEqual(robot.windows, [])

    def test_full_queue_blocks_new_requests(self):
        robot = SimulatedRobot([0.1, 0.1])
        robot.capacity = 1
        with self.assertRaisesRegex(RuntimeError, "underflow"):
            robot.runner(20, 2).run()
        self.assertEqual((len(robot.predictions), len(robot.windows)), (1, 1))

    def test_missing_execution_receipt_is_an_error(self):
        robot = SimulatedRobot([0.1])
        runner = robot.runner(20, 1)
        status = robot.status
        runner.status_window = lambda: {**status(), "completed_window_ids": []}
        with self.assertRaisesRegex(RuntimeError, "did not execute every"):
            runner.run()


class ReplyValidationTest(unittest.TestCase):
    CONTEXT = {"request_id": "r", "task_id": "t", "interval_s": 0.05}

    @staticmethod
    def reply(**changes):
        return {
            "id": "r", "task_id": "t", "type": "joint_delta_rad",
            "action_semantics": "joint_delta_rad", "units": "rad",
            "joint_order": [f"J{index}" for index in range(1, 8)],
            "horizon": 2, "action_interval_s": 0.05, "actions": [[0.0] * 7] * 2, **changes}

    def test_accepts_matching_reply(self):
        self.assertEqual(len(validate_reply(self.reply(), **self.CONTEXT)), 2)

    def test_rejects_every_contract_violation(self):
        for changes in (
            {"id": "old"}, {"task_id": "old"}, {"units": "deg"}, {"type": "absolute"},
            {"action_semantics": "joint_absolute_rad"}, {"joint_order": ["J1"]},
            {"horizon": 64}, {"action_interval_s": 0.1}, {"action_interval_s": None},
            {"actions": [[0.0] * 8] * 2}, {"actions": [[float("nan")] * 7] * 2}, {"actions": []},
        ):
            with self.subTest(changes), self.assertRaises(ValueError):
                validate_reply(self.reply(**changes), **self.CONTEXT)


class ClosedLoopPrefetchTest(unittest.TestCase):
    @staticmethod
    def reply(prefix=0):
        return {
            "id": f"request-{prefix}",
            "action_interval_s": 0.05,
            "actions": [[float(prefix + index)] * 7 for index in range(64)],
        }

    def test_prefetch_selects_twenty_step_window(self):
        with ClosedLoopPrefetch(lambda: self.reply(), 20) as loop:
            loop.prefetch()
            window = loop.take()
            self.assertEqual(len(window.actions), 20)
            self.assertEqual(window.source_horizon, 64)

    def test_rejects_parallel_prefetch_and_invalid_result(self):
        with ClosedLoopPrefetch(lambda: self.reply(), 20) as loop:
            loop.prefetch()
            with self.assertRaises(RuntimeError):
                loop.prefetch()
            loop.take()
            loop._infer_window = lambda: {"actions": []}
            loop.prefetch()
            with self.assertRaises(ValueError):
                loop.take()

    def test_slow_inference_is_visible_to_caller_thread(self):
        done = threading.Event()

        def slow():
            time.sleep(0.05)
            done.set()
            return self.reply(4)

        with ClosedLoopPrefetch(slow, 20) as loop:
            loop.prefetch()
            self.assertFalse(done.is_set())
            window = loop.take()
            self.assertTrue(done.is_set())
            self.assertEqual(window.request_id, "request-4")

    def test_window_continuity_accepts_matching_endpoint_and_rejects_jump(self):
        continuity = WindowContinuity(1e-6)
        first = Window("a", [[0.001] * 7, [0.002] * 7], 0.05, 64)
        continuity.commit([0.0] * 7, first)
        self.assertEqual(continuity.endpoint, [0.003] * 7)
        continuity.commit([0.003] * 7, Window("b", [[0.0] * 7], 0.05, 64))
        with self.assertRaises(ValueError):
            continuity.commit([0.1] * 7, Window("c", [[0.0] * 7], 0.05, 64))

    def test_sequencer_accepts_five_continuous_windows(self):
        counter = iter(range(5))

        def infer():
            index = next(counter)
            return {
                "id": f"request-{index}",
                "action_interval_s": 0.05,
                "actions": [[0.001] * 7 for _ in range(64)],
            }

        with ClosedLoopSequencer(infer, [0.0] * 7, 20) as loop:
            loop.start_cycle()
            for _ in range(4):
                window = loop.next_cycle()
                self.assertEqual(len(window.actions), 20)
            for actual in loop.continuity.endpoint:
                self.assertAlmostEqual(actual, 0.1, places=12)

    def test_sequencer_stops_when_next_window_is_invalid(self):
        values = iter(
            [
                self.reply(0),
                {"id": "bad", "action_interval_s": 0.05, "actions": []},
            ]
        )
        with ClosedLoopSequencer(lambda: next(values), [0.0] * 7, 20) as loop:
            loop.start_cycle()
            first_endpoint = loop.continuity.endpoint
            with self.assertRaises(ValueError):
                loop.next_cycle()
            self.assertEqual(loop.continuity.endpoint, first_endpoint)

    def test_window_queue_tracks_ten_continuous_windows(self):
        queue = WindowQueue([0.0] * 7, capacity=2)
        for index in range(10):
            window = Window(str(index), [[0.001] * 7], 0.05, 64)
            queue.append(window)
            self.assertEqual(queue.pop().request_id, str(index))
        self.assertEqual((queue.accepted, queue.completed, queue.depth), (10, 10, 0))
        self.assertAlmostEqual(queue.continuity.endpoint[0], 0.01, places=12)

    def test_window_queue_fails_closed_on_full_and_underflow(self):
        queue = WindowQueue([0.0] * 7, capacity=1)
        with self.assertRaises(RuntimeError):
            queue.pop()
        queue.append(Window("a", [[0.001] * 7], 0.05, 64))
        with self.assertRaises(RuntimeError):
            queue.append(Window("b", [[0.001] * 7], 0.05, 64))


if __name__ == "__main__":
    unittest.main()
