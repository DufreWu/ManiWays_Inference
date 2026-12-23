import threading
import time
import unittest

from jetson.closed_loop import ClosedLoopPrefetch, WindowContinuity, ClosedLoopSequencer, WindowQueue
from jetson.closed_loop import Window, ClosedLoopSimulatorRunner, HardwareClosedLoopRunner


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

    def test_simulator_runner_prefetches_during_consumption(self):
        inferred = 0
        consuming = threading.Event()
        prefetched_while_consuming = threading.Event()
        appended = []

        def infer():
            nonlocal inferred
            inferred += 1
            if inferred > 1 and consuming.wait(1.0):
                prefetched_while_consuming.set()
            return self.reply(inferred)

        def consume(window):
            consuming.set()
            time.sleep(0.02)
            consuming.clear()

        with ClosedLoopSimulatorRunner(
            infer, appended.append, consume, [0.0] * 7, 20, 3
        ) as runner:
            self.assertEqual(runner.run(), 3)
        self.assertTrue(prefetched_while_consuming.is_set())
        self.assertEqual([window.request_id for window in appended],
                         ["request-1", "request-2", "request-3"])

    def test_simulator_runner_does_not_append_failed_prefetch(self):
        replies = iter([self.reply(1), {"id": "bad", "actions": []}])
        appended = []
        with ClosedLoopSimulatorRunner(
            lambda: next(replies), appended.append, lambda window: None,
            [0.0] * 7, 20, 2,
        ) as runner:
            with self.assertRaises(ValueError):
                runner.run()
        self.assertEqual([window.request_id for window in appended], ["request-1"])

    def test_simulator_runner_rejects_prefetch_underflow(self):
        calls = 0
        appended = []

        def infer():
            nonlocal calls
            calls += 1
            if calls > 1:
                time.sleep(0.05)
            return self.reply(calls)

        with ClosedLoopSimulatorRunner(
            infer, appended.append, lambda window: None,
            [0.0] * 7, 20, 2,
        ) as runner:
            with self.assertRaisesRegex(RuntimeError, "underflow"):
                runner.run()
        self.assertEqual([window.request_id for window in appended], ["request-1"])

    def test_hardware_runner_completes_all_windows(self):
        replies = iter(self.reply(index) for index in range(3))
        appended = []
        statuses = iter([
            {"state": "active"}, {"state": "active"},
            {"state": "active"}, {"state": "completed"},
        ])
        with HardwareClosedLoopRunner(
            lambda: next(replies), appended.append, lambda: next(statuses),
            [0.0] * 7, 20, 3, poll_interval_s=0.0,
        ) as runner:
            self.assertEqual(runner.run(), 3)
        self.assertEqual(len(appended), 3)

    def test_hardware_runner_rejects_early_controller_stop(self):
        replies = iter([self.reply(1), self.reply(2)])
        appended = []
        with HardwareClosedLoopRunner(
            lambda: next(replies), appended.append,
            lambda: {"state": "completed"}, [0.0] * 7, 20, 2,
        ) as runner:
            with self.assertRaisesRegex(RuntimeError, "underflow"):
                runner.run()
        self.assertEqual(len(appended), 1)


if __name__ == "__main__":
    unittest.main()
