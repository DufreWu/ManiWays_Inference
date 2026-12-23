import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from common import config
from jetson.robot_client import RobotClient
from robot.robot_server import RobotBackend, create_server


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
