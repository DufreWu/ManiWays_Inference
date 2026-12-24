import unittest
from common import ROOT, config
from robot.robot_server import RobotBackend, ControllerBridge
from robot.trajectory_planner import plan_chunk, check_stop_and_jerk


class RuntimeTests(unittest.TestCase):
    def simulator(self):
        backend = RobotBackend("mock", config("robot"), executable=ROOT/"build/franka_controller", robot_ip="-")
        self.addCleanup(backend.close)
        return backend

    def test_stop_latches_and_feedback(self):
        backend = self.simulator()
        state = backend.state()
        self.assertEqual(state["dq"], [0.] * 7)
        self.assertIsNone(state["O_T_EE"])
        backend.queue_chunk([[0.] * 7], .05, state["q"])
        self.assertTrue(backend.stop_loop()["stop_confirmed"])
        self.assertEqual(backend.closed_loop_status()["state"], "stopped")
        with self.assertRaisesRegex(ValueError, "latched"):
            backend.next_queued_segment()
        with self.assertRaisesRegex(ValueError, "latched"):
            backend.queue_chunk([[0.] * 7], .05, state["q"])

    def test_bad_feedback(self):
        bridge = object.__new__(ControllerBridge)
        bridge.live = True
        bridge._request = lambda _: "0 " * 46
        with self.assertRaisesRegex(RuntimeError, "pose"):
            bridge.robot_state()
        bridge._request = lambda _: "0 " * 45 + "nan"
        with self.assertRaisesRegex(RuntimeError, "feedback"):
            bridge.robot_state()

    def test_jerk_and_terminal_rest(self):
        plan = plan_chunk([0]*7, [[.0001]*7], interval_s=.05, velocity_limit_rad_s=.9,
                          acceleration_limit_rad_s2=.9, low=[-1]*7, high=[1]*7)
        check_stop_and_jerk(plan, 49)
        with self.assertRaisesRegex(ValueError, "jerk"):
            check_stop_and_jerk(plan, 47)
        plan.knot_velocity[-1, 0] = .01
        with self.assertRaisesRegex(ValueError, "rest"):
            check_stop_and_jerk(plan, 49)

    def test_history(self):
        from jetson.buffers import History
        h = History(2)
        for i in range(3):
            h.push(i, str(i))
        self.assertIsNone(h.nearest(0, .1))
        self.assertEqual(h.nearest(1.02, .03)[1], "1")
        with self.assertRaises(ValueError):
            h.push(2, "duplicate")

    def test_receipts(self):
        from jetson.action_buffer import CommittedActions
        from jetson.closed_loop import Window
        buf = CommittedActions()
        win = Window("w", [[0]*7], .05, 64)
        with self.assertRaises(RuntimeError):
            buf.commit(win, dict(queued=False))
        buf.commit(win, dict(queued=True, target_q=[0]*7))
        buf.update(dict(executed_steps=1, accepted_steps=1, remaining_s=0))
        self.assertFalse(buf.pending)
        with self.assertRaises(RuntimeError):
            buf.update(dict(executed_steps=0, accepted_steps=1, remaining_s=0))

    def test_buffered_history_two(self):
        from jetson.buffers import ObservationProcessor
        from jetson.camera_capture import Cameras
        cfg = dict(config("camera"), width=8, height=8)
        with ObservationProcessor(Cameras(cfg, False), self.simulator(), cfg, config("robot"), False) as stream:
            first = stream.observe("pick", False)[1]
            self.assertIsNone(first["image_history"][0])
            second = stream.observe("pick", True)[1]
            self.assertEqual(len(second["image_history"][0]), 3)

    def test_async_stop_during_inference(self):
        import time
        import threading
        from jetson.closed_loop import HardwareClosedLoopRunner, Prediction
        waiting = threading.Event()
        stopped = []
        calls = []
        def infer():
            if calls:
                waiting.wait(.5)
            return Prediction("a", [[0]*7]*20, .05, [0]*7, time.monotonic())
        def append(window, start):
            calls.append(window)
            return {"target_q": start}
        def status():
            if stopped:
                return {"state": "error"}
            stopped.append("trigger")
            return dict(state="active", executed_steps=18, accepted_steps=20, depth=1,
                        capacity=2, remaining_s=.1)
        def stop():
            stopped.append("stop")
            waiting.set()
            return {"stop_confirmed": True}
        runner = HardwareClosedLoopRunner(infer, append, status, 20, 2, interval_s=.05,
                    prefetch_steps=5, max_observation_age_s=1, stop_loop=stop)
        with self.assertRaisesRegex(RuntimeError, "underflow"):
            runner.run()
        self.assertEqual(stopped, ["trigger", "stop"])
        self.assertEqual(len(calls), 1)

    def test_controller_grid_matches_scalar(self):
        import numpy as np
        from robot.trajectory_planner import sample_curve
        plan = plan_chunk([0]*7, [[.0001]*7, [-.0002]*7, [.0003]*7], interval_s=.05,
                          velocity_limit_rad_s=.9, acceleration_limit_rad_s2=.9,
                          low=[-1]*7, high=[1]*7)
        times, q, v, a = sample_curve(plan)
        for t, pos, vel, acc in zip(times, q, v, a):
            x, y, z = plan.sample(t)
            np.testing.assert_allclose([pos, vel, acc], [x, abs(y), abs(z)], atol=1e-10)

    def test_lossless_history(self):
        import numpy as np
        from jetson.camera_capture import Cameras
        from server.preprocessing import preprocess
        camera = Cameras(dict(config("camera"), pickcube_lossless=True), False)
        frames = camera.capture()
        images, _, _, _, history, _ = preprocess(dict(images=frames, q=[0]*7, instruction="pick",
                                                      image_history=[None, frames]))
        self.assertIsNone(history[0])
        self.assertEqual(images["front"].shape, (384, 384, 3))
        np.testing.assert_array_equal(images["front"][0,0], [128,0,0])
        self.assertFalse(images["wrist"][:32].any())

    def test_pickcube_rejects_arm_only(self):
        from jetson.maniways_h64_adapter import native_h64_actions
        with self.assertRaisesRegex(ValueError, "H64x8"):
            native_h64_actions(dict(model_mode="pickcube", horizon=64, action_interval_s=.05,
                                    actions=[[0]*7]*64))

    def test_timed_gripper(self):
        backend = self.simulator()
        actions = [[0.]*7 + [g] for g in (0, -1, -1, 1)]
        plan = backend.queue_chunk(actions, .05, backend.q)
        self.assertEqual(plan["gripper_events"], [0,-1,0,1])
        for expected in [False, True, True, False]:
            backend.next_queued_segment()
            state = backend.state()
            self.assertEqual(state["gripper_is_grasped"], expected)
            self.assertAlmostEqual(state["gripper_position_m"], 0 if expected else .04)

    def test_qp(self):
        import numpy as np
        from robot.trajectory_safety import fit_knots
        raw = np.array([[.001]*7, [-.001]*7, [.001]*7])
        result = fit_knots([0]*7, raw, .0002, [-1]*7, [1]*7)
        self.assertLessEqual(abs(result-raw).max(), .0002000001)
        self.assertLess(np.linalg.norm(np.diff(result, n=2, axis=0)),
                        np.linalg.norm(np.diff(raw, n=2, axis=0)))
        np.testing.assert_array_equal(result[-1], raw[-1])

    def test_collision_and_stop(self):
        from sim_scene import scene
        from robot.trajectory_safety import check_scene
        plan = plan_chunk([0]*7, [[0]*7], interval_s=.05, velocity_limit_rad_s=.9,
                          acceleration_limit_rad_s2=.9, low=[-1]*7, high=[1]*7)
        cfg = scene()
        check_scene(plan, cfg, [-1]*7, [1]*7)
        with self.assertRaisesRegex(ValueError, "stopping"):
            check_scene(plan, cfg, [-.001]*7, [1]*7)
        cfg["obstacle_spheres"] = [[.035,0,.2,.01]]
        with self.assertRaisesRegex(ValueError, "environment"):
            check_scene(plan, cfg, [-1]*7, [1]*7)
        cfg = scene()
        cfg["mdh"] = [[0,0,0,0]]*7
        with self.assertRaisesRegex(ValueError, "self collision"):
            check_scene(plan, cfg, [-1]*7, [1]*7)

    def test_goal_requires_evidence(self):
        import tempfile
        from pathlib import Path
        from jetson.task_monitor import TaskMonitor
        state = dict(q=[0]*7, gripper_is_grasped=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"task.json"
            with TaskMonitor("a", path=path) as task:
                task.finish(state, state["q"], .005)
            self.assertIsNone(task.record["success"])
            with TaskMonitor("b", path=path, goal_check=lambda _: True) as task:
                task.finish(state, state["q"], .005)
            self.assertTrue(task.record["success"])
            with self.assertRaises(RuntimeError), TaskMonitor("c", path=path) as task:
                task.finish(dict(state, collision=True), state["q"], .005)
            self.assertEqual(task.record["phase"], "failed")

    def test_expired_image_and_skew(self):
        import time
        from types import SimpleNamespace
        from common import VIEWS
        from jetson.buffers import ObservationProcessor
        now = time.time_ns()
        meta = {k: {"timestamp_ns": now} for k in VIEWS}
        meta["left"]["timestamp_ns"] -= 100_000_000
        camera = SimpleNamespace(capture=lambda: {}, last_capture_metadata=meta)
        stream = ObservationProcessor(camera, None, config("camera"), config("robot"), False)
        self.assertIsNone(stream._images())
        with self.assertRaisesRegex(ValueError, "timestamp"):
            stream._images()
        stream.images.push(time.monotonic()-1, {})
        with self.assertRaisesRegex(TimeoutError, "stale"):
            stream.check()

    def test_missing_hardware_scene_fails_closed(self):
        from robot.trajectory_safety import check_window
        plan = plan_chunk([0]*7, [[0]*7], interval_s=.05, velocity_limit_rad_s=.9,
                          acceleration_limit_rad_s2=.9, low=[-1]*7, high=[1]*7)
        with self.assertRaisesRegex(ValueError, "jerk"):
            check_window(plan, config("robot"), True)
        with self.assertRaisesRegex(ValueError, "collision"):
            check_window(plan, dict(config("robot"), hardware_jerk_rad_s3=1), True)

    def test_slow_encoding_does_not_block_history_sampling(self):
        import time
        from common import VIEWS
        from jetson.buffers import ObservationProcessor

        class SlowCamera:
            captures = 0

            def capture_rgb(self):
                self.captures += 1
                now = time.time_ns()
                self.last_capture_metadata = {k: {"timestamp_ns": now} for k in VIEWS}
                return self.captures

            def encode_frames(self, pixels):
                time.sleep(.09)
                return {k: str(pixels) for k in VIEWS}

        camera = SlowCamera()
        cfg = dict(config("camera"), pickcube_lossless=True)
        with ObservationProcessor(camera, self.simulator(), cfg, config("robot"), False) as stream:
            stream.observe("pick", False)
            _, obs, _ = stream.observe("pick", True)
            previous, current = obs["image_history"]
            self.assertLess(int(previous["front"]), int(current["front"]))
            self.assertGreater(camera.captures, int(current["front"]))
            self.assertTrue(all(25 <= x <= 75 for x in stream.last_sync["history_ms"]))

    def test_match_checks_each_camera_and_skips_bad_nearest_pair(self):
        from common import VIEWS
        from jetson.buffers import ObservationProcessor
        stream = ObservationProcessor(None, None, config("camera"), config("robot"), False)
        stream.offset = 0
        def add(name, ms):
            meta = {k: {"timestamp_ns": v*1000000} for k, v in zip(VIEWS, ms)}
            stream.images.push(sum(ms)/3000, (name, meta))
        add("valid", [936, 936, 936])
        add("bad", [930, 960, 960])
        add("current", [1010, 995, 995])
        stream.states.push(1., {"_uncertainty_s": .001})
        match = stream._match(.99, True)
        self.assertEqual(match[3], "valid")
        stream.images.items.popleft()
        self.assertIsNone(stream._match(.99, True))
        self.assertIn("History 2", stream.wait_reason)
