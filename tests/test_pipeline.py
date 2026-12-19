import base64
import json
import subprocess
import time
import unittest

import cv2
import numpy as np

from common import ROOT, config
from jetson.action_buffer import ActionBuffer
from server.preprocessing import preprocess
from server.vla_model import (
    CheckpointContract,
    LanguageEmbedder,
    ModelInferenceError,
    ModelConfigurationError,
    ManiWaysRDTModel,
    create_model,
)


class Pipeline(unittest.TestCase):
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
        self.assertEqual(len(ActionBuffer(reply, "a", time.monotonic(), cfg).queue), 64)

    def test_mock_model(self):
        self.assertEqual(create_model({"mode": "mock"}).predict({}, [0] * 7, "x"),
                         [[0.0] * 7])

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

    def test_rdt_rejects_missing_verified_runtime(self):
        cfg = config("model")
        cfg["mode"] = "rdt"
        with self.assertRaises(ModelConfigurationError) as error:
            ManiWaysRDTModel(cfg)
        self.assertIn("verified ManiWays-specific runtime", str(error.exception))
        self.assertIn("76 checkpoint body-style keys", str(error.exception))

    def test_controller(self):
        cfg = config("robot")
        args = [ROOT / "build/franka_controller", "sim", "-", "0.5", "0.01",
                *map(str, cfg["sim_min"] + cfg["sim_max"])]
        result = subprocess.run(args, text=True, capture_output=True,
            input="state\nmove 0.005 0 0 0 0 0 0\nstate\nmove 1 0 0 0 0 0 0\n")
        self.assertEqual(float(result.stdout.splitlines()[2].split()[0]), 0.005)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("limit violation", result.stderr)
