import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from common import config
from jetson.robot_client import RobotClient
from robot.robot_server import ControllerBridge, RobotBackend, create_server
from robot.trajectory_planner import plan_chunk


class ChunkPipelineTest(unittest.TestCase):
    def setUp(self):
        self.cfg = config("robot")
        self.backend = RobotBackend("dry-run", self.cfg)
        self.server = create_server("127.0.0.1", 0, self.backend)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.client = RobotClient("127.0.0.1", self.server.server_port)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.backend.close()

    def test_large_model_chunk_is_time_scaled_without_execution(self):
        state = self.client.state()
        actions = [[0.35, 0, 0, 0, 0, 0, 0], [0.0] * 7]
        plan = self.client.validate_chunk(
            actions,
            self.cfg["model_action_interval_s"],
            state["q"],
            state["state_id"],
        )
        self.assertGreater(plan["duration_s"], 1.0)
        self.assertEqual(plan["state_id"], state["state_id"])
        result = self.client.execute_chunk(
            actions,
            self.cfg["model_action_interval_s"],
            state["q"],
            state["state_id"],
            plan["command_id"],
        )
        self.assertFalse(result["executed"])
        self.assertTrue(result["valid"])

    def test_chunk_rejects_tampering(self):
        state = self.client.state()
        actions = [[0.1, 0, 0, 0, 0, 0, 0]]
        plan = self.client.validate_chunk(
            actions,
            self.cfg["model_action_interval_s"],
            state["q"],
            state["state_id"],
        )
        changed = [[0.09, 0, 0, 0, 0, 0, 0]]
        with self.assertRaises(Exception):
            self.client.execute_chunk(
                changed,
                self.cfg["model_action_interval_s"],
                state["q"],
                state["state_id"],
                plan["command_id"],
            )

    def test_cpp_mock_simulator_executes_chunk_to_target(self):
        executable = Path("build/franka_controller").resolve()
        if not executable.is_file():
            self.skipTest("build the C++ franka_controller simulator first")
        backend = RobotBackend("mock", self.cfg, executable=executable, robot_ip="-")
        state = backend.state()
        actions = [[0.001, 0, 0, 0, 0, 0, 0], [0.001, 0, 0, 0, 0, 0, 0]]
        try:
            plan = backend.validate_chunk(
                actions, self.cfg["model_action_interval_s"], state["q"], state["state_id"]
            )
            result = backend.execute_chunk(
                actions, self.cfg["model_action_interval_s"], state["q"], state["state_id"],
                plan["command_id"]
            )
            self.assertTrue(result["executed"])
            for actual, target in zip(result["q"], plan["target_q"]):
                self.assertAlmostEqual(actual, target, places=12)
        finally:
            backend.close()

    def test_cpp_simulator_queues_continuous_windows(self):
        executable = Path("build/franka_controller").resolve()
        if not executable.is_file():
            self.skipTest("build the C++ franka_controller simulator first")
        bridge = ControllerBridge(executable, "-", self.cfg, mode="sim")
        try:
            start = bridge.state()
            first_plan = plan_chunk(
                start, [[start[0] + 0.001, *start[1:]]], interval_s=0.05,
                velocity_limit_rad_s=self.cfg["max_velocity_rad_s"],
                acceleration_limit_rad_s2=self.cfg["max_acceleration_rad_s2"],
                low=self.cfg["sim_min"], high=self.cfg["sim_max"],
            )
            first_target = first_plan.targets[-1].tolist()
            second_plan = plan_chunk(
                first_target, [[first_target[0] + 0.001, *first_target[1:]]],
                interval_s=0.05,
                velocity_limit_rad_s=self.cfg["max_velocity_rad_s"],
                acceleration_limit_rad_s2=self.cfg["max_acceleration_rad_s2"],
                low=self.cfg["sim_min"], high=self.cfg["sim_max"],
            )
            second_target = second_plan.targets[-1].tolist()
            third_plan = plan_chunk(
                second_target, [[second_target[0] + 0.001, *second_target[1:]]],
                interval_s=0.05,
                velocity_limit_rad_s=self.cfg["max_velocity_rad_s"],
                acceleration_limit_rad_s2=self.cfg["max_acceleration_rad_s2"],
                low=self.cfg["sim_min"], high=self.cfg["sim_max"],
            )
            def command(plan):
                return {
                    "chunk_targets": plan.targets.tolist(),
                    "chunk_durations": plan.segment_duration_s.tolist(),
                    "chunk_velocities": plan.knot_velocity.tolist(),
                    "chunk_accelerations": plan.knot_acceleration.tolist(),
                }
            self.assertEqual(bridge.queue_trajectory(command(first_plan), start), 1)
            self.assertEqual(bridge.queue_trajectory(command(second_plan), first_target), 2)
            with self.assertRaisesRegex(RuntimeError, "queue is full"):
                bridge.queue_trajectory(command(third_plan), second_target)
            bridge.next_queued_segment()
            self.assertEqual(bridge.queue_trajectory(command(third_plan), second_target), 2)
            bridge.next_queued_segment()
            bridge.next_queued_segment()
            self.assertAlmostEqual(bridge.state()[0], start[0] + 0.003, places=12)
            with self.assertRaisesRegex(RuntimeError, "queue underflow"):
                bridge.next_queued_segment()
        finally:
            bridge.close()

    def test_http_simulator_queue_consumes_multiple_windows(self):
        executable = Path("build/franka_controller").resolve()
        if not executable.is_file():
            self.skipTest("build the C++ franka_controller simulator first")
        backend = RobotBackend("mock", self.cfg, executable=executable, robot_ip="-")
        server = create_server("127.0.0.1", 0, backend)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        client = RobotClient("127.0.0.1", server.server_port)
        try:
            state = client.state()
            endpoint = list(state["q"])
            for window in range(2):
                action = [0.001] + [0.0] * 6
                queued = client.queue_chunk(
                    [action], self.cfg["model_action_interval_s"], endpoint
                )
                self.assertTrue(queued["queued"])
                endpoint = queued["target_q"]
            first = client.next_queued_segment()
            second = client.next_queued_segment()
            self.assertEqual(first["remaining_segments"], 1)
            self.assertEqual(second["remaining_segments"], 0)
            for actual, target in zip(second["q"], endpoint):
                self.assertAlmostEqual(actual, target, places=12)
        finally:
            server.shutdown()
            server.server_close()
            backend.close()

    def test_mock_simulator_allows_append_during_realtime_consumption(self):
        class FakeBridge:
            def __init__(self, *args, **kwargs):
                self.process = type("Process", (), {"poll": lambda self: None})()
                self.q = list(self_cfg["initial_q"])
                self.depth = 0
            def state(self):
                return list(self.q)
            def queue_trajectory(self, plan, start_q):
                self.depth += 1
                return self.depth
            def next_queued_segment(self):
                self.q = [value for value in self.q]
            def close(self):
                pass

        self_cfg = dict(self.cfg)
        self_cfg["_simulator_time_scale"] = 4.0
        sleeping = threading.Event()
        release = threading.Event()

        def pause(duration):
            observed_waits.append(duration)
            sleeping.set()
            if not release.wait(1.0):
                raise AssertionError("test did not release segment duration")

        observed_waits = []

        with patch("robot.robot_server.ControllerBridge", FakeBridge), \
             patch("robot.robot_server.time.sleep", pause):
            backend = RobotBackend("mock", self_cfg, executable=Path("unused"), robot_ip="-")
            try:
                start = backend.state()["q"]
                first = backend.queue_chunk([[0.001] + [0.0] * 6], 0.05, start)
                errors = []
                thread = threading.Thread(
                    target=lambda: errors.append(backend.next_queued_segment())
                    if not errors else None,
                    daemon=True,
                )
                thread.start()
                self.assertTrue(sleeping.wait(1.0))
                second = backend.queue_chunk(
                    [[0.001] + [0.0] * 6], 0.05, first["target_q"]
                )
                self.assertEqual(second["depth"], 2)
                release.set()
                thread.join(1.0)
                self.assertFalse(thread.is_alive())
                self.assertEqual(len(errors), 1)
                self.assertGreater(observed_waits[0], 0.0)
            finally:
                release.set()
                backend.close()

    def test_hardware_single_segment_gate_stays_disabled_by_default(self):
        cfg = dict(self.cfg)
        class FakeBridge:
            def __init__(self, *args, **kwargs):
                self.process = type("Process", (), {"poll": lambda self: None})()
            def state(self):
                return list(cfg["initial_q"])
            def close(self):
                pass
        with patch("robot.robot_server.ControllerBridge", FakeBridge):
            backend = RobotBackend("hardware", cfg, executable=Path("unused"), enable_motion=True)
            try:
                state = backend.state()
                actions = [[0.0001, 0, 0, 0, 0, 0, 0]]
                plan = backend.validate_chunk(actions, .05, state["q"], state["state_id"])
                with self.assertRaisesRegex(Exception, "not enabled"):
                    backend.execute_chunk(actions, .05, state["q"], state["state_id"], plan["command_id"])
            finally:
                backend.close()

    def test_hardware_trajectory_rejects_multiple_segments_without_controller(self):
        cfg = dict(self.cfg)
        cfg["_enable_trajectory"] = True
        class FakeBridge:
            def __init__(self, *args, **kwargs):
                self.process = type("Process", (), {"poll": lambda self: None})()
            def state(self):
                return list(cfg["initial_q"])
            def close(self):
                pass
        with patch("robot.robot_server.ControllerBridge", FakeBridge):
            backend = RobotBackend("hardware", cfg, executable=Path("unused"), enable_motion=True)
            try:
                state = backend.state()
                actions = [[0.0001, 0, 0, 0, 0, 0, 0]] * 2
                plan = backend.validate_chunk(actions, .05, state["q"], state["state_id"])
                with self.assertRaisesRegex(Exception, "model chunk execution is not enabled"):
                    backend.execute_chunk(actions, .05, state["q"], state["state_id"], plan["command_id"])
            finally:
                backend.close()

    def test_hardware_closed_loop_requires_dedicated_gate(self):
        cfg = dict(self.cfg)
        class FakeBridge:
            def __init__(self, *args, **kwargs):
                self.process = type("Process", (), {"poll": lambda self: None})()
            def state(self):
                return list(cfg["initial_q"])
            def closed_loop_status(self):
                return {"state": "idle", "depth": 0}
            def close(self):
                pass
        with patch("robot.robot_server.ControllerBridge", FakeBridge):
            backend = RobotBackend("hardware", cfg, executable=Path("unused"), enable_motion=True)
            try:
                with self.assertRaisesRegex(Exception, "not enabled"):
                    backend.queue_chunk(
                        [[0.0001] + [0.0] * 6], 0.05, cfg["initial_q"]
                    )
            finally:
                backend.close()

    def test_hardware_closed_loop_rebases_initial_window_to_controller_state(self):
        cfg = dict(self.cfg)
        cfg["_enable_hardware_closed_loop"] = True
        class FakeBridge:
            def __init__(self, *args, **kwargs):
                self.process = type("Process", (), {"poll": lambda self: None})()
                self.q = list(cfg["initial_q"])
                self.q[0] += 0.001
                self.queued_start = None
            def state(self):
                return list(self.q)
            def closed_loop_status(self):
                return {"state": "idle", "depth": 0}
            def queue_trajectory(self, plan, start_q):
                self.queued_start = list(start_q)
                return 1
            def close(self):
                pass
        with patch("robot.robot_server.ControllerBridge", FakeBridge):
            backend = RobotBackend("hardware", cfg, executable=Path("unused"), enable_motion=True)
            try:
                requested = backend.state()
                backend.queue_chunk(
                    [[0.0001] + [0.0] * 6], 0.05, cfg["initial_q"]
                )
                self.assertEqual(backend.controller.queued_start, requested["q"])
            finally:
                backend.close()

    def test_hardware_model_chunk_gate_is_disabled_by_default(self):
        cfg = dict(self.cfg)
        class FakeBridge:
            def __init__(self, *args, **kwargs):
                self.process = type("Process", (), {"poll": lambda self: None})()
            def state(self):
                return list(cfg["initial_q"])
            def close(self):
                pass
        with patch("robot.robot_server.ControllerBridge", FakeBridge):
            backend = RobotBackend("hardware", cfg, executable=Path("unused"), enable_motion=True)
            try:
                state = backend.state()
                actions = [[0.0005, 0, 0, 0, 0, 0, 0]] * 2
                plan = backend.validate_chunk(actions, .05, state["q"], state["state_id"])
                with self.assertRaisesRegex(Exception, "model chunk execution is not enabled"):
                    backend.execute_chunk(actions, .05, state["q"], state["state_id"], plan["command_id"])
            finally:
                backend.close()


if __name__ == "__main__":
    unittest.main()
