import subprocess
import time
import unittest

from common import ROOT, config
from jetson.action_buffer import ActionBuffer


class Pipeline(unittest.TestCase):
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

    def test_controller(self):
        cfg = config("robot")
        args = [ROOT / "build/franka_controller", "sim", "-", "0.5", "0.01",
                *map(str, cfg["sim_min"] + cfg["sim_max"])]
        result = subprocess.run(args, text=True, capture_output=True,
            input="state\nmove 0.005 0 0 0 0 0 0\nstate\nmove 1 0 0 0 0 0 0\n")
        self.assertEqual(float(result.stdout.splitlines()[2].split()[0]), 0.005)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("limit violation", result.stderr)
