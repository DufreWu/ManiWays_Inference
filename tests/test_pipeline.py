import base64
import io
from http.server import HTTPServer
import json
from pathlib import Path
import subprocess
import threading
import tempfile
import time
import unittest
from unittest.mock import patch
from urllib.request import ProxyHandler, Request, build_opener, urlopen

import cv2
import numpy as np

from common import ROOT, config
from jetson.action_buffer import ActionBuffer
from jetson.camera_capture import Cameras
from jetson.action_test import request_mock_action
from jetson import vla_client
from jetson.observation_manager import capture_pair, observe, require_live_cameras
from jetson.vla_client import TaskSession, infer
from jetson.maniways_h64_adapter import native_h64_actions
from jetson.robot_client import RobotClient, RobotClientError
from robot.robot_server import RobotBackend, create_server as create_robot_server
from robot.motion_test import run_motion_test
from robot.motion_test import fresh_state
from server.inference_server import Handler as InferenceHandler
from server.preprocessing import preprocess
from server.vla_model import (
    CheckpointContract,
    LanguageEmbedder,
    ModelInferenceError,
    ModelConfigurationError,
    ManiWaysRDTModel,
    PickCubeModel,
    create_model,
)


class Pipeline(unittest.TestCase):
    def setUp(self):
        logs = tempfile.TemporaryDirectory()
        self.addCleanup(logs.cleanup)
        redirect = patch("jetson.task_monitor.TASK_FILE", Path(logs.name)/"task.json")
        redirect.start()
        self.addCleanup(redirect.stop)

    def test_native_timing_rejection_only_previews_locally(self):
        cfg = config("robot")
        state = dict(q=list(cfg["initial_q"]), q_d=list(cfg["initial_q"]), mode="read-only", state_id="2")
        state["q"][2] = 0.0002
        state["q_d"][2] = -0.0001
        client = RobotClient("localhost", 9000)
        actions = [[0, 0, 0.003, 0, 0, 0, 0, 1]] + [[0] * 8] * 63
        error = RobotClientError("model action timing is dynamically infeasible")
        with patch.object(client, "_request", side_effect=error) as send, \
                patch("builtins.print") as log:
            with self.assertRaisesRegex(SystemExit, "Offline preview only.*3.200s"):
                vla_client._preview_chunk(client, actions, 0.05, state, cfg, cfg["initial_q"])
            send.assert_called_once()
            self.assertEqual(send.call_args[0][1], "/trajectory/validate")
            self.assertEqual(send.call_args[0][2]["actions"], actions)
            self.assertRegex(log.call_args[0][0], r"acceleration=.*step=1 J3")
            self.assertRegex(log.call_args[0][0], r"Steps 2-64 .*acceleration=.*step=2 J3")
            j3 = next(call[0][0] for call in log.call_args_list if call[0][0].startswith("J3 "))
            self.assertEqual(j3.split()[1:], ["+0.000000", "+0.000200", "-0.000100",
                                             "+0.003000", "+0.003200", "+0.003300"])
            send.side_effect = RobotClientError("snapshot is stale")
            with self.assertRaisesRegex(RobotClientError, "snapshot is stale"):
                vla_client._preview_chunk(client, actions, 0.05, state, cfg, cfg["initial_q"])

    def test_pickcube_dry_run_gripper_preview(self):
        arm = [0.001 * i for i in range(7)]
        raw = [0.9994301199913025] + [1.0001757144927979] * 62 + [1.008597493171692]
        actions = [arm + [g] for g in raw]
        with patch("builtins.print") as log:
            preview = vla_client._pickcube_preview_actions(actions)
        self.assertIn("63/64", log.call_args[0][0])
        self.assertEqual(preview, [actions[0]] + [arm + [1.0]] * 63)
        self.assertEqual([row[7] for row in actions], raw)
        self.assertEqual(vla_client._pickcube_preview_actions([arm + [-1.01]]),
                         [arm + [-1.0]])
        client = RobotClient("localhost", 9000)
        with patch.object(client, "_chunk_request") as send:
            for bad in (1.011, -1.011, float("nan"), float("inf"), True, "1"):
                with self.assertRaises(RobotClientError):
                    client.validate_chunk(vla_client._pickcube_preview_actions([arm + [bad]]),
                                          0.05, [0.0] * 7, "1")
            send.assert_not_called()

    def test_gripper_prediction_diagnostics(self):
        client = RobotClient("localhost", 9000)
        actions = [[0.0] * 7 + [1.0], [0.0] * 7 + [-1.0]]
        with patch.object(client, "_chunk_request") as send:
            client.validate_chunk(actions, 0.05, [0.0] * 7, "1")
            self.assertEqual(send.call_args[0][2]["actions"], actions)
            send.reset_mock()
            for value in (1.001, -1.02, float("nan"), float("inf"), "1", True):
                actions[1][7] = value
                with self.assertRaisesRegex(RobotClientError, "step 2/2") as error:
                    client.validate_chunk(actions, 0.05, [0.0] * 7, "1")
                self.assertIn(repr(value), str(error.exception))
            send.assert_not_called()

    @staticmethod
    def encoded_images():
        image = np.full((4, 4, 3), (10, 20, 30), dtype=np.uint8)
        ok, data = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        assert ok
        encoded = base64.b64encode(data).decode()
        return {name: encoded for name in ("front", "left", "wrist")}

    def test_buffer(self):
        reply = dict(id="a", type="joint_delta_rad", actions=[[0.] * 7])
        cfg = config("robot")
        with self.assertRaises(TimeoutError):
            ActionBuffer(reply, "a", time.monotonic() - cfg["max_age_s"], cfg).pop()
        with self.assertRaises(ValueError):
            ActionBuffer(reply, "b", time.monotonic(), cfg)
        for value in (float("nan"), 1.0):
            reply["actions"][0][0] = value
            with self.assertRaises(ValueError):
                ActionBuffer(reply, "a", time.monotonic(), cfg)
        reply["actions"] = [[0.0] * 7] * 64
        reply["action_interval_s"] = cfg["model_action_interval_s"]
        self.assertEqual(len(ActionBuffer(reply, "a", time.monotonic(), cfg).queue), 64)
        reply["type"] = "joint_delta_rad_plus_gripper"
        reply["actions"] = [[0.0] * 7 + [-1.0]]
        buffer = ActionBuffer(reply, "a", time.monotonic(), cfg)
        self.assertEqual(buffer.pop(), [0.0] * 7)
        self.assertEqual(buffer.gripper_commands, [-1.0])

    def test_mock_model(self):
        actions = create_model({"mode": "mock"}).predict({}, [0] * 7, "x")
        self.assertEqual(len(actions), 1)
        self.assertEqual(len(actions[0]), 7)
        self.assertTrue(all(np.isfinite(actions[0])))
        self.assertLessEqual(max(map(abs, actions[0])), config("robot")["max_delta_rad"])

    def test_native_h64_adapter_preserves_chunk(self):
        actions = [[0.0] * 8 for _ in range(64)]
        reply = {"horizon": 64, "action_interval_s": 0.05, "actions": actions}
        self.assertIs(native_h64_actions(reply), actions)
        with self.assertRaises(ValueError):
            native_h64_actions({**reply, "action_interval_s": 0.1})

    def test_preprocess_history_and_gripper(self):
        images = self.encoded_images()
        obs = dict(
            id="x",
            instruction="test",
            q=[0.0] * 7,
            images=images,
            image_history=[images, images],
            gripper_position_m=0.04,
        )
        decoded, q, instruction, metadata, history, gripper = preprocess(obs)
        self.assertEqual(set(decoded), {"front", "left", "wrist"})
        self.assertEqual(instruction, "test")
        self.assertEqual(q, [0.0] * 7)
        self.assertEqual(len(history), 2)
        self.assertEqual(gripper, 0.04)
        self.assertEqual(metadata, {})

    def test_checkpoint_contract(self):
        model_cfg = config("model")
        if not Path(model_cfg["checkpoint_path"]).is_dir():
            self.skipTest("RTX checkpoint is not mounted in this environment")
        contract = CheckpointContract(model_cfg["checkpoint_path"])
        self.assertEqual(contract.horizon, 64)
        self.assertEqual(contract.control_frequency_hz, 20.0)
        self.assertAlmostEqual(contract.action_step_s, 0.05)
        state_low = contract.normalization["state_min"]
        normalized = contract.normalize_state(state_low[:7], state_low[7])
        np.testing.assert_allclose(normalized, [-1.0] * 8)
        restored = contract.denormalize_action(np.zeros((64, 8)))
        expected = (np.asarray(contract.normalization["action_min"])
                    + np.asarray(contract.normalization["action_max"])) / 2
        np.testing.assert_allclose(restored[0], expected)

    def test_precomputed_language_contract(self):
        cfg = config("model")
        if not Path(cfg["checkpoint_path"]).is_dir():
            self.skipTest("RTX checkpoint is not mounted in this environment")
        contract = CheckpointContract(cfg["checkpoint_path"])
        embedder = LanguageEmbedder(
            contract, cfg["language"], contract.root, cfg["device"], cfg["dtype"]
        )
        embeddings, mask = embedder.encode(contract.manifest["instruction"])
        self.assertEqual(tuple(embeddings.shape), (1, 21, 4096))
        self.assertEqual(embeddings.dtype, __import__("torch").bfloat16)
        self.assertEqual(tuple(mask.shape), (1, 21))
        self.assertTrue(mask.dtype == __import__("torch").bool)
        self.assertTrue(bool(mask.all()))
        with self.assertRaises(ModelInferenceError):
            embedder.encode("different instruction")

    def test_rdt_loads_verified_runtime(self):
        cfg = config("model")
        cfg["mode"] = "rdt"
        if not Path(cfg["checkpoint_path"]).is_dir():
            self.skipTest("RTX checkpoint is not mounted in this environment")
        model = ManiWaysRDTModel(cfg)
        self.assertEqual(type(model.runtime).__module__, "maniways_rdt.runtime")
        self.assertEqual(model.runtime.loaded_weight_count, 400)
        self.assertEqual(model.runtime.loaded_body_weight_count, 76)
        embeddings, mask = model.language.encode(model.contract.manifest["instruction"])
        images = [np.zeros((32, 48, 3), dtype=np.uint8) for _ in range(6)]
        output = model.runtime.predict_normalized(
            images=images,
            state=np.zeros(8, dtype=np.float32),
            language_embeddings=embeddings,
            language_attention_mask=mask,
        )
        self.assertEqual(output.shape, (64, 8))
        self.assertTrue(np.isfinite(output).all())

    def test_controller(self):
        cfg = config("robot")
        executable = ROOT / "build" / "franka_controller"
        self.assertTrue(executable.exists(), "build the C++ target before running tests")
        args = [executable, "sim", "-", str(cfg["trajectory_duration_s"]),
                str(cfg["max_delta_rad"]),
                *map(str, cfg["sim_min"] + cfg["sim_max"])]
        result = subprocess.run(args, text=True, capture_output=True,
            input="state\nmove 0.005 0 0 0 0 0 0\nstate\nmove 1 0 0 0 0 0 0\n")
        self.assertEqual(float(result.stdout.splitlines()[2].split()[0]), 0.005)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("limit violation", result.stderr)

    def test_robot_http_modes_and_validation(self):
        cfg = config("robot")
        backend = RobotBackend("mock", cfg)
        server = create_robot_server("127.0.0.1", 0, backend)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = RobotClient("127.0.0.1", server.server_port)
            self.assertEqual(client.status()["mode"], "mock")
            state = client.state()
            initial = state["q"]
            action = [0.005, 0, 0, 0, 0, 0, 0]
            checked = client.validate(
                action, cfg["trajectory_duration_s"], initial, state["state_id"]
            )
            self.assertTrue(checked["valid"])
            result = client.execute(
                action, cfg["trajectory_duration_s"], initial, state["state_id"],
                checked["command_id"],
            )
            self.assertTrue(result["executed"])
            self.assertAlmostEqual(client.state()["q"][0], initial[0] + action[0])
        finally:
            server.shutdown()
            server.server_close()
            backend.close()

    def test_robot_chunk_executes_and_confirms_gripper(self):
        cfg = config("robot")
        backend = RobotBackend("mock", cfg)
        state = backend.state()
        close = [[0.0001] + [0.0] * 6 + [-1.0]]
        validated = backend.validate_chunk(
            close, cfg["model_action_interval_s"], state["q"], state["state_id"]
        )
        result = backend.execute_chunk(
            close, cfg["model_action_interval_s"], state["q"], state["state_id"],
            validated["command_id"]
        )
        self.assertTrue(result["gripper_result"]["confirmed"])
        measured = backend.state()
        self.assertTrue(measured["gripper_is_grasped"])
        self.assertEqual(measured["gripper_position_m"], 0.0)

        opened = [[0.0] * 7 + [1.0]]
        validated = backend.validate_chunk(
            opened, cfg["model_action_interval_s"], measured["q"], measured["state_id"]
        )
        backend.execute_chunk(
            opened, cfg["model_action_interval_s"], measured["q"], measured["state_id"],
            validated["command_id"]
        )
        released = backend.state()
        self.assertFalse(released["gripper_is_grasped"])
        self.assertEqual(released["gripper_position_m"], cfg["gripper_open_position_m"])

    def test_distributed_mock_pipeline(self):
        robot_cfg = config("robot")
        robot_backend = RobotBackend("mock", robot_cfg)
        robot_server = create_robot_server("127.0.0.1", 0, robot_backend)
        inference_server = HTTPServer(("127.0.0.1", 0), InferenceHandler)
        inference_server.model = create_model({"mode": "mock"})
        threads = [threading.Thread(target=s.serve_forever, daemon=True)
                   for s in (robot_server, inference_server)]
        for thread in threads:
            thread.start()
        try:
            robot = RobotClient("127.0.0.1", robot_server.server_port)
            cameras = Cameras(config("camera"), False)
            started, observation, _ = observe(cameras, robot, "Hold position")
            self.assertIsNone(observation["image_history"][0])
            request = Request(
                f"http://127.0.0.1:{inference_server.server_port}/infer",
                json.dumps(observation).encode(),
                {"Content-Type": "application/json"},
            )
            with urlopen(request, timeout=2) as response:
                reply = json.loads(response.read())
            action = ActionBuffer(reply, observation["id"], started, robot_cfg).pop()
            validation = robot.validate(
                action, robot_cfg["trajectory_duration_s"], observation["q"],
                observation["robot_state_id"],
            )
            result = robot.execute(
                action, robot_cfg["trajectory_duration_s"], observation["q"],
                observation["robot_state_id"], validation["command_id"],
            )
            self.assertTrue(result["executed"])
            self.assertEqual(reply["model_mode"], "mock")
        finally:
            for server in (robot_server, inference_server):
                server.shutdown()
                server.server_close()
            robot_backend.close()
            cameras.close()

    def test_standalone_motion_test_is_dry_run_by_default(self):
        cfg = config("robot")
        backend = RobotBackend("mock", cfg)
        server = create_robot_server("127.0.0.1", 0, backend)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = RobotClient("127.0.0.1", server.server_port)
            before = client.state()["q"]
            result = run_motion_test(
                client, cfg, joint=2, displacement=0.002,
                duration=cfg["trajectory_duration_s"], execute=False,
            )
            self.assertFalse(result["executed"])
            self.assertEqual(client.state()["q"], before)
            self.assertAlmostEqual(result["target_q"][1], before[1] + 0.002)
            self.assertEqual(client.status()["actions_executed"], 0)
        finally:
            server.shutdown()
            server.server_close()
            backend.close()

    def test_validation_uses_issued_state_snapshot_when_measurements_drift(self):
        cfg = config("robot")

        class DriftingStateBackend(RobotBackend):
            def state(self):
                # Simulate small measurement variation between consecutive FCI reads.
                with self.lock:
                    self.q[2] += 0.0001
                    return self._remember_state(self.q)

        backend = DriftingStateBackend("mock", cfg)
        server = create_robot_server("127.0.0.1", 0, backend)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = RobotClient("127.0.0.1", server.server_port)
            first = client.state()
            second = client.state()
            difference = second["q"][2] - first["q"][2]
            self.assertGreater(difference, 0)
            self.assertLess(difference, cfg["expected_state_tolerance_rad"])
            action = [0.002, 0, 0, 0, 0, 0, 0]
            validated = client.validate(
                action, cfg["trajectory_duration_s"], first["q"], first["state_id"]
            )
            expected = [q + delta for q, delta in zip(first["q"], action)]
            self.assertEqual(validated["state_id"], first["state_id"])
            np.testing.assert_allclose(validated["state_q"], first["q"], rtol=0, atol=0)
            np.testing.assert_allclose(validated["target_q"], expected, rtol=0, atol=1e-15)
            self.assertNotEqual(validated["state_q"][2], second["q"][2])
        finally:
            server.shutdown()
            server.server_close()
            backend.close()

    def test_validated_robot_command_rejects_duplicate(self):
        cfg = config("robot")
        backend = RobotBackend("mock", cfg)
        server = create_robot_server("127.0.0.1", 0, backend)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = RobotClient("127.0.0.1", server.server_port)
            state = client.state()
            action = [0.001, 0, 0, 0, 0, 0, 0]
            validated = client.validate(
                action, cfg["trajectory_duration_s"], state["q"], state["state_id"]
            )
            client.execute(
                action, cfg["trajectory_duration_s"], state["q"],
                state["state_id"], validated["command_id"],
            )
            with self.assertRaises(RobotClientError) as error:
                client.execute(
                    action, cfg["trajectory_duration_s"], state["q"],
                    state["state_id"], validated["command_id"],
                )
            self.assertIn("duplicate", str(error.exception))
            self.assertEqual(client.status()["actions_executed"], 1)
        finally:
            server.shutdown()
            server.server_close()
            backend.close()

    def test_action_test_uses_synthetic_observation_and_dry_run(self):
        cfg = config("robot")
        robot_backend = RobotBackend("mock", cfg)
        robot_server = create_robot_server("127.0.0.1", 0, robot_backend)
        inference_server = HTTPServer(("127.0.0.1", 0), InferenceHandler)
        inference_server.model = create_model({"mode": "mock"})
        threads = [threading.Thread(target=s.serve_forever, daemon=True)
                   for s in (robot_server, inference_server)]
        for thread in threads:
            thread.start()
        try:
            robot = RobotClient("127.0.0.1", robot_server.server_port)
            before = robot.state()["q"]
            action = request_mock_action(
                robot, config("camera"), cfg, instruction="action test",
                vla_url=f"http://127.0.0.1:{inference_server.server_port}/infer",
                timeout_s=2.0,
            )
            self.assertEqual(len(action), 7)
            result = __import__(
                "robot.motion_test", fromlist=["run_action_test"]
            ).run_action_test(
                robot, cfg, action=action, duration=cfg["trajectory_duration_s"],
                execute=False,
            )
            self.assertFalse(result["executed"])
            self.assertEqual(robot.status()["actions_executed"], 0)
            self.assertEqual(robot.state()["q"], before)
        finally:
            for server in (robot_server, inference_server):
                server.shutdown()
                server.server_close()
            robot_backend.close()

    def test_client_ignores_remote_wall_clock_skew(self):
        cfg = config("robot")

        class SkewedStateClient:
            def state(self):
                state = {
                    "q": list(cfg["initial_q"]),
                    "state_id": "skewed",
                    "timestamp": time.time() + 0.832,
                }
                return state

        state, q = fresh_state(SkewedStateClient(), cfg["max_age_s"])
        self.assertEqual(state["state_id"], "skewed")
        self.assertEqual(q, cfg["initial_q"])

    def test_stale_snapshot_and_command_are_rejected(self):
        cfg = config("robot")
        backend = RobotBackend("mock", cfg)
        server = create_robot_server("127.0.0.1", 0, backend)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = RobotClient("127.0.0.1", server.server_port)
            state = client.state()
            action = [0.001, 0, 0, 0, 0, 0, 0]
            backend._state_snapshots[state["state_id"]]["created_mono"] -= (
                cfg["max_age_s"] + 1.0
            )
            with self.assertRaises(RobotClientError) as snapshot_error:
                client.validate(
                    action, cfg["trajectory_duration_s"], state["q"], state["state_id"]
                )
            self.assertIn("stale", str(snapshot_error.exception))

            fresh = client.state()
            validated = client.validate(
                action, cfg["trajectory_duration_s"], fresh["q"], fresh["state_id"]
            )
            backend._validated_commands[validated["command_id"]]["issued_mono"] -= (
                cfg["max_age_s"] + 1.0
            )
            with self.assertRaises(RobotClientError) as command_error:
                client.execute(
                    action, cfg["trajectory_duration_s"], fresh["q"],
                    fresh["state_id"], validated["command_id"],
                )
            self.assertIn("stale", str(command_error.exception))
            self.assertEqual(client.status()["actions_executed"], 0)
        finally:
            server.shutdown()
            server.server_close()
            backend.close()

    def test_pickcube_adapter_protocol(self):
        class FakePolicy:
            native_image_size = (4, 4)
            manifest = {"instruction": "fixed checkpoint instruction"}

            def __init__(self):
                self.reset_seed = None
                self.reset_count = 0
                self.call = None

            def reset(self, seed, **kwargs):
                self.reset_seed = seed
                self.reset_count += 1

            def predict(self, qpos, previous, current):
                self.call = (np.array(qpos), previous, current)
                actions = np.zeros((64, 8), dtype=np.float32)
                actions[:, :7] = np.arange(1, 65, dtype=np.float32)[:, None] * 0.001
                return actions

        fake = FakePolicy()
        with patch.object(PickCubeModel, "_load_policy", return_value=fake):
            model = PickCubeModel({
                "source_path": "/unused",
                "checkpoint_path": "/unused",
                "initial_seed": 7,
            })
        frame = {
            "front": np.full((4, 4, 3), 1, dtype=np.uint8),
            "left": np.full((4, 4, 3), 2, dtype=np.uint8),
            "wrist": np.full((4, 4, 3), 3, dtype=np.uint8),
        }
        output = model.predict(
            frame,
            [0.0] * 7,
            fake.manifest["instruction"],
            image_history=[frame, frame],
            gripper_position_m=0.04,
        )
        self.assertEqual(fake.reset_seed, 7)
        np.testing.assert_allclose(fake.call[0][-2:], [0.04, 0.04])
        self.assertEqual(set(fake.call[1]), {"external", "wrist", "external_top"})
        self.assertEqual(fake.call[2]["external"].shape, (4, 4, 3))
        self.assertEqual(fake.call[2]["external_top"][0, 0, 0], 2)
        self.assertEqual(len(output), 64)
        np.testing.assert_allclose(output[0], [0.001] * 7 + [0.0], atol=1e-7)
        np.testing.assert_allclose(output[1], [0.001] * 7 + [0.0], atol=1e-7)
        model.begin_task("same-task")
        model.begin_task("same-task")
        self.assertEqual(fake.reset_count, 2)
        self.assertEqual(fake.reset_seed, 8)
        model.predict(frame, [0.0] * 7, fake.manifest["instruction"],
                      image_history=[None, frame], gripper_position_m=0.04)
        self.assertIsNone(fake.call[1])
        with self.assertRaisesRegex(ModelInferenceError, "task_id"):
            model.begin_task(None)
        with self.assertRaisesRegex(ModelInferenceError, "expected 1280x720"):
            model._prepare_frames({name: np.zeros((2, 3, 3), np.uint8) for name in frame})

    def pickcube_server(self, **config_overrides):
        """Inference server around a policy that draws z once per reset."""
        class StylePolicy:
            native_image_size = (384, 384)
            manifest = {"instruction": config("model")["instruction"]}
            seeds, histories, style_state, redraw = [], [], None, False

            def reset(self, seed, **kwargs):
                self.seeds.append(seed)
                self.style_state = None

            def predict(self, qpos, previous, current):
                self.histories.append(previous)
                if self.style_state is None or self.redraw:
                    self.style_state = {"z": [float(len(self.histories))]}
                return np.column_stack((np.tile(qpos[:7], (64, 1)), np.ones(64)))

        policy = StylePolicy()
        policy.seeds, policy.histories = [], []
        with patch.object(PickCubeModel, "_load_policy", return_value=policy):
            model = PickCubeModel({"source_path": "/unused", "checkpoint_path": "/unused",
                                   "instruction": config("model")["instruction"],
                                   **config_overrides})
        server = HTTPServer(("127.0.0.1", 0), InferenceHandler)
        server.model = model
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return policy, f"http://127.0.0.1:{server.server_port}"

    def task_session(self, url, *, require_live=False, cameras=None):
        robot_cfg = config("robot")
        backend = RobotBackend("mock", robot_cfg)
        self.addCleanup(backend.close)
        http = build_opener(ProxyHandler({}))
        return TaskSession(
            cameras or Cameras(config("camera"), False), backend, config("model")["instruction"],
            lambda obs: infer(http, url + "/infer", obs, 5.0),
            camera_cfg=config("camera"), robot_cfg=robot_cfg, require_live=require_live)

    def test_task_keeps_style_and_reports_missing_history_once(self):
        policy, url = self.pickcube_server()
        task = self.task_session(url)
        first, second = task.predict(), task.predict()
        self.assertEqual(policy.seeds, [0])
        self.assertIsNone(policy.histories[0])
        self.assertEqual(set(policy.histories[1]), {"external", "wrist", "external_top"})
        self.assertEqual(task.style, [1.0])
        self.assertNotEqual(first.request_id, second.request_id)
        np.testing.assert_allclose(first.targets[-1][:7], first.observed_q)
        self.task_session(url).predict()
        self.assertEqual(policy.seeds, [0, 1])
        # Another client took over the server, so this task would get a new z.
        with self.assertRaisesRegex(ValueError, "style z"):
            task.predict()
        task = self.task_session(url)
        task.predict()
        policy.redraw = True
        with self.assertRaisesRegex(RuntimeError, "style z"):
            task.predict()

    def test_status_reports_instruction_and_config_must_match(self):
        _, url = self.pickcube_server()
        with urlopen(url + "/status", timeout=2) as response:
            self.assertEqual(json.loads(response.read())["instruction"],
                             config("model")["instruction"])
        with self.assertRaisesRegex(ModelConfigurationError, "instruction disagrees"):
            self.pickcube_server(instruction="Hold position")

    def test_training_view_crops_and_pads(self):
        with patch.object(PickCubeModel, "_load_policy", return_value=type(
                "Policy", (), {"native_image_size": (384, 384), "manifest": {"instruction": "x"}})()):
            model = PickCubeModel({"source_path": "/unused", "checkpoint_path": "/unused"})
        white = np.full((720, 1280, 3), 255, np.uint8)
        front = np.zeros((720, 1280, 3), np.uint8)
        front[:, 280:1000] = 255
        outside_wrist = white.copy()
        outside_wrist[:, 400:1264] = 0
        views = model._prepare_frames({"front": front, "left": 255 - front, "wrist": white})
        self.assertTrue((views["external"] == 255).all())
        self.assertTrue((views["external_top"] == 0).all())
        wrist = views["wrist"]
        self.assertEqual(wrist.shape, (384, 384, 3))
        self.assertTrue((wrist[:32] == 0).all() and (wrist[-32:] == 0).all())
        self.assertTrue((wrist[32:-32] == 255).all())
        views = model._prepare_frames({"front": front, "left": front, "wrist": outside_wrist})
        self.assertTrue((views["wrist"] == 0).all())

    def test_hardware_motion_requires_live_cameras(self):
        _, url = self.pickcube_server()
        with self.assertRaisesRegex(ValueError, "requires the live"):
            self.task_session(url, require_live=True).predict()
        camera_cfg = config("camera")
        fresh = {name: {"serial_number": serial, "timestamp_ns": time.time_ns()}
                 for name, serial in camera_cfg["serial_numbers"].items()}
        require_live_cameras(fresh, camera_cfg, 0.5)
        fresh["wrist"]["timestamp_ns"] -= 2 * 10**9
        with self.assertRaisesRegex(ValueError, "wrist camera frame is stale"):
            require_live_cameras(fresh, camera_cfg, 0.5)

    def test_client_refuses_hardware_motion_without_cameras(self):
        class HardwareRobot:
            def __init__(self, *args):
                pass

            def status(self):
                return {"mode": "hardware", "motion_enabled": True}

        with patch("jetson.vla_client.RobotClient", HardwareRobot), \
             patch("jetson.vla_client._inference_status", return_value=None), \
             patch("sys.argv", ["vla_client", "--motion"]), \
             patch("sys.stderr", io.StringIO()) as stderr:
            with self.assertRaises(SystemExit):
                vla_client.main()
        self.assertIn("requires --cameras", stderr.getvalue())

    def test_capture_pair_checks_frame_spacing(self):
        class FakeCameras:
            def __init__(self, step_ns):
                self.step_ns, self.count = step_ns, 0

            def capture(self):
                self.count += 1
                self.last_capture_metadata = {"front": {"timestamp_ns": self.count * self.step_ns}}
                return self.count

        sleeps = []
        good = capture_pair(FakeCameras(50_000_000), 0.05, 0.034, sleep=sleeps.append)
        self.assertEqual(good[:2], (1, 2))
        self.assertAlmostEqual(sleeps[0], 0.05, places=2)
        with self.assertRaisesRegex(RuntimeError, "control interval"):
            capture_pair(FakeCameras(0), 0.05, 0.034, sleep=sleeps.append)

    def test_closed_loop_client_against_cpp_simulator(self):
        """Whole client path; only the policy and the cameras are synthetic."""
        executable = ROOT / "build" / "franka_controller"
        self.assertTrue(executable.exists(), "build the C++ target before running tests")
        robot_cfg = config("robot")
        backend = RobotBackend("mock", robot_cfg, executable=executable, robot_ip="-")
        robot_server = create_robot_server("127.0.0.1", 0, backend)
        threading.Thread(target=robot_server.serve_forever, daemon=True).start()
        self.addCleanup(backend.close)
        self.addCleanup(robot_server.server_close)
        self.addCleanup(robot_server.shutdown)

        class ArmOnlyModel:
            mode, horizon, action_step_s = "test", 64, 0.05
            action_semantics = "joint_delta_rad"
            requests = []

            def predict(self, images, q, instruction, metadata, history, gripper):
                self.requests.append((list(q), history[0] is None))
                return [[0.00001] + [0.0] * 6 for _ in range(64)]

        model = ArmOnlyModel()
        inference_server = HTTPServer(("127.0.0.1", 0), InferenceHandler)
        inference_server.model = model
        threading.Thread(target=inference_server.serve_forever, daemon=True).start()
        self.addCleanup(inference_server.server_close)
        self.addCleanup(inference_server.shutdown)
        network = {**config("network"), "port": inference_server.server_port,
                   "robot_server_port": robot_server.server_port}
        # A generous lead keeps the test independent of machine load.
        settings = {"network": network,
                    "robot": {**robot_cfg, "closed_loop_prefetch_steps": 20}}
        with patch("jetson.vla_client.config", lambda name: settings.get(name) or config(name)), \
             patch("sys.argv", ["vla_client", "--local", "--vla-chunk", "--closed-loop",
                                "--steps", "3", "--execution-window-steps", "30"]):
            vla_client.main()
        status = backend.closed_loop_status()
        self.assertEqual((status["state"], status["completed_windows"]), ("completed", 3))
        self.assertEqual([missing for _, missing in model.requests], [True, False, False])
        # Each request saw motion that had happened by then, not the initial or final pose.
        positions = [q[0] for q, _ in model.requests]
        self.assertEqual(positions[0], robot_cfg["initial_q"][0])
        self.assertTrue(0 < positions[1] < 30e-5 - 1e-9)
        self.assertTrue(positions[1] < positions[2] < 60e-5 - 1e-9)

    def test_pickcube_dry_run_then_timed_h64(self):
        policy, url = self.pickcube_server()
        robot_cfg = dict(config("robot"), closed_loop_prefetch_steps=10,
                         fit_max_error_rad=.0001)
        backend = RobotBackend("mock", robot_cfg, executable=ROOT/"build/franka_controller", robot_ip="-")
        server = create_robot_server("127.0.0.1", 0, backend)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(backend.close)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        network = dict(config("network"), port=int(url.rsplit(":", 1)[1]),
                       robot_server_port=server.server_port)
        settings = {"network": network, "robot": robot_cfg,
                    "camera": dict(config("camera"), width=384, height=384)}
        positions = []
        predict = policy.predict

        def pick(qpos, previous, current):
            positions.append(float(qpos[7]))
            values = predict(qpos, previous, current)
            values[:, 7] = -1.
            return values

        with patch.object(policy, "predict", pick), \
                patch("jetson.vla_client.config", lambda name: settings.get(name) or config(name)):
            with patch("sys.argv", ["vla_client", "--local", "--dry-run"]):
                vla_client.main()
            self.assertEqual(backend.closed_loop_status()["accepted_windows"], 0)
            self.assertFalse(backend.state()["gripper_is_grasped"])
            with patch("sys.argv", ["vla_client", "--local", "--closed-loop", "--vla-chunk",
                                   "--steps", "2", "--execution-window-steps", "20"]):
                vla_client.main()
        self.assertEqual(policy.seeds, [0, 1])
        self.assertEqual([x is None for x in policy.histories], [True, True, False])
        self.assertEqual(positions, [.04, .04, 0.])
        self.assertTrue(backend.state()["gripper_is_grasped"])
        self.assertEqual(backend.closed_loop_status()["completed_windows"], 2)

    def test_trace_keeps_raw_h64_and_rejections(self):
        policy, url = self.pickcube_server()
        backend = RobotBackend("dry-run", config("robot"))
        self.addCleanup(backend.close)
        server = create_robot_server("127.0.0.1", 0, backend)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        network = dict(config("network"), port=int(url.rsplit(":", 1)[1]),
                       robot_server_port=server.server_port)
        settings = {"network": network, "camera": dict(config("camera"), width=384, height=384)}
        predict = policy.predict

        def reject(qpos, previous, current):
            values = predict(qpos, previous, current)
            values[-1, 2] += .01
            values[:, 7] = 1.0105278491973877 if previous is None else 1.002
            return values

        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp)/"trace.jsonl"
            with patch.object(policy, "predict", reject), \
                    patch("jetson.vla_client.config", lambda name: settings.get(name) or config(name)), \
                    patch("sys.argv", ["vla_client", "--local", "--dry-run", "--steps", "2",
                                       "--trace-jsonl", str(trace)]), patch("sys.stdout", io.StringIO()) as log:
                with self.assertRaisesRegex(SystemExit, "timing rejected 1/2, gripper rejected 1/2"):
                    vla_client.main()
            rows = [json.loads(line) for line in trace.read_text().splitlines()]
            self.assertEqual([r["has_history"] for r in rows], [False, True])
            self.assertEqual(rows[0]["reply"]["actions"][0][7], 1.0105278491973877)
            self.assertEqual(rows[1]["reply"]["actions"][0][7], 1.002)
            self.assertEqual(len(backend._validated_commands), 0)
            self.assertNotIn("images", rows[0])
            for section in ("Steps 1-3:", "Steps 4-61:", "Steps 62-64:"):
                self.assertIn(section, log.getvalue())
            self.assertEqual(backend.actions_executed, 0)
