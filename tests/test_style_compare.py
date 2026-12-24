import unittest

import numpy as np

from server.style_compare import REFS, VIEWS, compare


class FakePolicy:
    fault = None

    def reset(self, seed, *, style_z=None, prior_seed=None):
        self.z = style_z or [0.]
        self.step = 0

    def predict(self, qpos, previous, current):
        assert (previous is None) == (self.step == 0)
        noise = self.z[0] if self.fault == "noise" else 0
        self.style_state = dict(z=[self.z[0]+(self.step if self.fault == "style" else 0)])
        draw = dict(completed=True, noise_sha256=str(noise), draw_index=self.step)
        self.prediction_state = dict(input_sha256=str(current[VIEWS[0]]),
                                     action_sampling=dict(last_draw=draw))
        self.step += 1
        return np.zeros((64,8))


class Comparison(unittest.TestCase):
    def setUp(self):
        self.data = {}
        self.styles = {}
        for i, ref in enumerate(REFS):
            self.styles[ref] = [float(i+1)]
            self.data[ref+"_q"] = np.zeros((5,9))
            self.data[ref+"_expert"] = np.zeros((3,64,8))
            self.data[ref+"_steps"] = [0,1,4]
            for view in VIEWS:
                self.data[ref+"_"+view] = np.arange(4)

    def test_paired(self):
        from unittest.mock import patch
        with patch("builtins.print"):
            rows = compare(FakePolicy(), self.data, self.styles)
        self.assertEqual(len(rows),36)
        self.assertEqual([x["step"] for x in rows[:3]], [0,1,4])
        self.assertTrue(all(x["arm_mae_rad"] == 0 for x in rows))

    def test_unpaired_noise_or_z(self):
        from unittest.mock import patch
        for fault, reason in (("noise","unpaired"), ("style","changed style")):
            policy = FakePolicy()
            policy.fault = fault
            with patch("builtins.print"), self.assertRaisesRegex(ValueError,reason):
                compare(policy,self.data,self.styles)
