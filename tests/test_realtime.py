import json
import unittest
from dataclasses import FrozenInstanceError, replace
from realtime import (Boundary, Context, Grip, HandoffPlan, Mapping, STEP, wire, unpack)


class Contract(unittest.TestCase):
    def test_roundtrip(self):
        c = Context("task", "run", "req", 120, "1", 1, 2, STEP*26, 32)
        plan = HandoffPlan(c, "w", 300, 240, Boundary([0]*7), (), 7, (), (Grip("id",7,"close"),))
        self.assertEqual(unpack(json.loads(json.dumps(wire(plan)))), plan)
        with self.assertRaises(FrozenInstanceError):
            c.phase_version = 3
        with self.assertRaises(ValueError):
            replace(c, t_obs=0.1)
        with self.assertRaises(ValueError):
            replace(c, executed_ns=STEP*33)

    def test_mapping(self):
        stamp = Mapping.from_ping(100, 210, 120, 4).stamp(130, "camera", 250)
        self.assertEqual((stamp.raw_ns,stamp.t_sample,stamp.error_ns), (130,230,10))


class BufferTests(unittest.TestCase):
    def test_retained_pixels_and_gaps(self):
        import numpy as np
        from jetson.buffers import ImageBuffer
        b = ImageBuffer(2)
        rgb = np.zeros((720,1280,3), np.uint8)
        m = Mapping(0,1,1)
        b.push("front", 1, 1, "cal", m.stamp(10,"cam",11), rgb)
        rgb[:] = 1
        b.push("front", 1, 3, "cal", m.stamp(15,"cam",16), rgb)
        frames, gaps = b.read(0,20)
        self.assertEqual(gaps["front"], ((1,3),))
        self.assertIn("left", gaps)
        self.assertFalse(frames["front"][0].rgb.any())
        with self.assertRaises(ValueError):
            frames["front"][0].rgb.setflags(write=True)

    def test_causal_feedback(self):
        from jetson.buffers import StateBuffer, Feedback
        b = StateBuffer(max_age_ns=10)
        state = dict(progress_valid=True, arm_ns=10, grip_ns=8, q=[1]*7, q_d=[2]*7, dq=[0]*7,
                     q_command=[3]*7, O_T_EE=[0]*16, gripper_width_m=.08, gripper_is_grasped=False,
                     state_id="a", run_id="r", executed_ns=0, accepted_steps=0, queue_version=1,
                     collision=False, stop_requested=False)
        b.push(Feedback.from_state(state, 11))
        b.push(Feedback.from_state(dict(state, arm_ns=15,state_id="b"), 18))
        self.assertEqual(b.at(16).state_id, "a")
        self.assertEqual(b.at(18).gripper_position_m, .04)
        self.assertEqual([getattr(b.at(16), k)[0] for k in ("q","q_d","q_command")], [1,2,3])
        with self.assertRaises(TimeoutError):
            b.at(19)
        with self.assertRaises(ValueError):
            Feedback.from_state(dict(state, progress_valid=False), 15)


def reply(obs):
    return dict(id=obs["id"], task_id=obs["task_id"], context=obs["context"], protocol=1,
                camera_order=obs["camera_order"], model_mode="pickcube", horizon=64,
                type="joint_delta_rad_plus_gripper", action_semantics="joint_delta_rad_plus_gripper",
                action_interval_s=.05, joint_order=["J%d"%i for i in range(1,8)],
                units=["rad"]*7+["normalized"], style_z=[.1]*16, style={"source":"prior","seed":1},
                actions=[[x]+[0]*6+[-.5] for x in [.01,.02,.01]+[0]*61])


class Policy(unittest.TestCase):
    def test_out_of_range_never_produces_a_block_or_hides_style_change(self):
        from realtime import CAMERAS
        from jetson.rdt_async import AsyncRDT
        from jetson.closed_loop import GripperRangeError

        def predict(obs):
            result = reply(obs)
            result["actions"][1][7] = 1.0001757144927979
            result["actions"][2][7] = -1.02
            if obs["id"] == "second":
                result["style_z"] = [.2]*16
            return result

        model = AsyncRDT(predict)
        self.addCleanup(model.close)
        images = dict.fromkeys(CAMERAS, "pixels")
        ctx = Context("t","r","first",100,"s",1,1,0,0)
        obs = dict(images=images, image_history=[None,images], state_id="s",
                   camera_order=CAMERAS, q=[.4]*7)
        with self.assertRaisesRegex(GripperRangeError, "step 2.*invalid_steps=2/64"):
            model.predict_async(obs,ctx).result(1)
        obs["image_history"][0] = images
        with self.assertRaisesRegex(ValueError, "style z changed"):
            model.predict_async(obs,replace(ctx, request_id="second")).result(1)


    def test_async_three_requests(self):
        from realtime import CAMERAS
        from jetson.rdt_async import AsyncRDT
        model = AsyncRDT(reply)
        self.addCleanup(model.close)
        images = dict.fromkeys(CAMERAS, "pixels")
        for i in range(3):
            ctx = Context("t", str(i), str(i), 100, "s", 1, i, 0, 0)
            obs = dict(images=images, image_history=[images if i else None, images],
                       state_id="s", camera_order=CAMERAS, q=[.4]*7)
            block = model.predict_async(obs, ctx).result(1)
            self.assertEqual(len(block.q_abs),64)
            self.assertAlmostEqual(block.q_abs[2][0],.44)
            self.assertEqual(block.grip_intent[2],-.5)
        with self.assertRaises(ValueError):
            model.predict_async(obs,ctx)
        for override in ({"context":{}},{"style_z":[0]*16},{"units":"deg"}):
            model.infer = lambda x: {**reply(x), **override}
            with self.assertRaises(ValueError):
                model.predict_async(obs,replace(ctx,request_id=str(override))).result(1)


class Timing(unittest.TestCase):
    def test_select(self):
        from realtime import selection
        c = Context("t","r","i",0,"s",0,1,26*STEP,32)
        self.assertEqual(selection(c,(),64,32), (7,32,()))
        close = Grip("g",7,"close")
        self.assertEqual(selection(c,(close,),64,32), (7,0,(close,)))
        with self.assertRaises(ValueError):
            selection(c,(replace(close,row=6),),64,32)
        with self.assertRaises(ValueError):
            selection(replace(c,executed_ns=26*STEP+1),(),64,32)


from common import ROOT, config
from realtime import GuardResult, Segment, TaskDecision
from robot.action_buffer import ActionBuffer
from robot.robot_server import RobotBackend


@unittest.skipUnless((ROOT/"build/franka_controller").exists(), "build simulator first")
class Control(unittest.TestCase):
    def setUp(self):
        self.t = 10*STEP
        self.b = RobotBackend("mock",dict(config("robot"),_simulator_time_scale=10000),
                              executable=ROOT/"build/franka_controller",robot_ip="-")
        self.addCleanup(self.b.close)
        self.a = ActionBuffer(self.b,self,"task",lambda row: None,lambda: self.t)
        self.d = TaskDecision("approach",1,True,("close",))
        self.run_id,v = self.a.begin_run("task","",self.d)
        self.a.read()
        s = self.a.snapshot_at(self.t)
        c = Context("task",self.run_id,"req",self.t,s.state_id,v,1,0,0)
        self.plan = HandoffPlan(c,"w",0,s.deadline_ns,s.boundary,(),1,(s.boundary.q,)*3,())

    def prepare(self, plan, *args):
        return GuardResult("ACCEPT",curve=tuple(Segment(Boundary(q)) for q in plan.targets))

    def test_once_and_expiry(self):
        token = self.a.prepare(self.plan)
        args = token.candidate_id,1,"w"
        with self.assertRaises(ValueError):
            self.a.commit(args[0],0,"w")
        self.assertEqual(self.a.commit(*args),self.a.lookup("w"))
        with self.assertRaises(ValueError):
            self.a.commit(*args)
        for i in range(3):
            self.b.next_queued_segment()
            self.t += STEP
            self.a.read()
        self.assertEqual(self.a.snapshot_at(self.t).state,"completed")
        self.assertEqual(self.a.snapshot_at(self.t-STEP).executed_ns,2*STEP)
        self.assertEqual([r.kind for r in self.a.poll_events()].count("COMPLETED"),1)
        with self.assertRaises(ValueError):
            self.a.begin_run("task",self.run_id,self.d)

    def test_deadline(self):
        token = self.a.prepare(self.plan)
        self.t = token.expires_ns
        with self.assertRaises(ValueError):
            self.a.commit(token.candidate_id,1,"w")
        self.assertFalse(self.b._queue_window_ids)

    def test_revocation(self):
        token = self.a.prepare(self.plan)
        self.a.permit(self.run_id,TaskDecision("wait",2,False))
        with self.assertRaises(ValueError):
            self.a.commit(token.candidate_id,1,"w")
        self.assertTrue(self.a.request_stop("manual")["stop_confirmed"])
        with self.assertRaises(ValueError):
            self.a.begin_run("task",self.run_id,self.d)

    def test_stop_overtakes_guard(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        entered, release = Event(), Event()
        old = self.prepare
        def block(*args):
            entered.set()
            release.wait(2)
            return old(*args)
        self.prepare = block
        with ThreadPoolExecutor(1) as pool:
            f = pool.submit(self.a.prepare,self.plan)
            self.assertTrue(entered.wait(1))
            self.a.request_stop("abort")
            self.assertFalse(f.done())
            release.set()
            with self.assertRaises(ValueError):
                f.result()
        self.assertFalse(self.b._queue_window_ids)

    def test_http(self):
        import threading
        from robot.robot_server import create_server
        from jetson.robot_client import RobotClient, RealtimeClient, RobotClientError
        server = create_server("127.0.0.1",0,self.b)
        worker = threading.Thread(target=server.serve_forever,daemon=True)
        worker.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        robot = RobotClient(*server.server_address)
        client = RealtimeClient(robot,"task")
        self.assertEqual(client.read()["run_id"],self.run_id)
        token = client.prepare(self.plan)
        receipt = client.commit(token.candidate_id,1,"w")
        self.assertEqual(client.lookup("w"),receipt)
        with self.assertRaises(RobotClientError):
            robot.queue_chunk([], .05, [0]*7)
        with self.assertRaises(RobotClientError):
            RealtimeClient(robot,"foreign").read()
        self.assertTrue(client.request_stop("test")["stop_confirmed"])


@unittest.skipUnless((ROOT/"build/franka_controller").exists(), "build simulator first")
class Integration(unittest.TestCase):
    def setup_sim(self, close=False):
        from jetson.mock_realtime import Simulation
        self.rows = []
        self.sim = Simulation(close,self.rows.append)
        self.addCleanup(self.sim.close)
        return self.sim,self.sim.scheduler

    def records(self, name):
        return [r for r in self.rows if r["stage"]==name]

    def test_normal(self):
        from jetson.realtime_log import metrics
        sim,runner = self.setup_sim()
        self.assertEqual(sim.run()["stop"],"CONFIRMED")
        block = self.records("prediction")[1]["block"]
        plan = self.records("plan")[1]["plan"]
        self.assertEqual(plan.targets,block.q_abs[6:38])
        self.assertEqual(plan.context.executed_ns,26*STEP)
        self.assertEqual(len(plan.prefix),6)
        self.assertEqual(self.records("observation")[1]["frames"],[[125]*3,[126]*3])
        self.assertEqual(sim.control.curve[32:],self.records("approved")[1]["approved"].curve)
        self.assertAlmostEqual(sim.backend.q[0],block.q_abs[6][0])
        self.assertEqual(metrics(wire(self.rows))["ms"]["accept"]["n"],2)

    def test_grasp_then_new_run(self):
        sim,runner = self.setup_sim(True)
        self.assertEqual(sim.run()["outcome"],"UNVERIFIED")
        p = self.records("plan")
        self.assertEqual(p[1]["plan"].targets,())
        self.assertEqual([r["decision"].phase for r in self.records("decision")],
                         ["approach","wait","carry"])
        self.assertNotEqual(p[1]["run_id"],p[2]["run_id"])
        self.assertEqual(len(self.records("observation")[2]["frames"]),2)
        self.assertEqual(len({r["block"].z_id for r in self.records("prediction")}),1)
        events = [r["receipt"] for r in self.records("receipt") if r["receipt"].kind=="GRIP"]
        self.assertEqual(len(events),1)
        self.assertEqual(events[0].executed_ns,32*STEP)

    def test_missing_ack(self):
        sim,runner = self.setup_sim()
        commit = sim.control.commit
        def drop(*args):
            commit(*args)
            raise TimeoutError("lost ack")
        sim.control.commit = drop
        sim.until(lambda: runner.version==2)
        self.assertEqual(len(self.records("commit_uncertain")),1)
        self.assertEqual(len(sim.control.curve),32)
        self.assertEqual(sim.backend.closed_loop_status()["accepted_windows"],1)

    def test_late_and_stalled(self):
        import threading
        sim,runner = self.setup_sim()
        sim.until(lambda: runner.version==2)
        release = threading.Event()
        runner.model.infer = lambda obs: (release.wait(2),sim.modules.infer(obs))[1]
        self.addCleanup(release.set)
        sim.advance(26)
        sim.until(lambda: runner.stage=="infer")
        sim.advance(5)
        sim.until(lambda:runner.result)
        release.set()
        self.assertIn("deadline",runner.result["reason"])
        self.assertEqual(len(sim.control.committed),1)
        self.assertEqual(sim.images.read(0,sim.t)[0]["front"][-1].frame_id,131)

    def test_phase_changed(self):
        sim,runner = self.setup_sim()
        sim.until(lambda: runner.stage=="infer")
        sim.modules.decision = TaskDecision("wait",2,False)
        sim.until(lambda: runner.result)
        self.assertFalse(sim.control.committed)
        self.assertIn("phase",runner.result["reason"])

    def test_guard_rejection(self):
        sim,runner = self.setup_sim()
        sim.modules.prepare = lambda *a: GuardResult("REJECT","collision")
        sim.until(lambda: runner.result)
        self.assertIn("collision",runner.result["reason"])
        self.assertFalse(sim.control.committed)

    def test_stop_unknown(self):
        sim,runner = self.setup_sim()
        sim.control.request_stop = lambda reason: (_ for _ in ()).throw(ConnectionError())
        runner.abort.set()
        sim.until(lambda: runner.result)
        self.assertEqual(runner.result["stop"],"UNKNOWN")

    def test_full_queue(self):
        sim,runner = self.setup_sim()
        sim.until(lambda: runner.version==2)
        sim.advance(26)
        sim.until(lambda: runner.version==3)
        self.assertEqual(sim.control.snapshot_at(sim.t).free,0)
        for _ in range(5):
            sim.tick()
        self.assertEqual(sim.modules.calls,2)

    def test_loss_before_resume(self):
        sim,runner = self.setup_sim(True)
        sim.until(lambda: runner.version==2)
        sim.advance(26)
        sim.until(lambda: runner.version==3)
        sim.advance(6)
        sim.until(lambda: runner.version==4)
        sim.backend.controller.gripper_state = lambda: (.04,False)
        sim.until(lambda: runner.result)
        self.assertIn("grasp lost",runner.result["reason"])
        self.assertEqual(len(sim.control.committed),2)

    def test_abort_during_commit(self):
        from threading import Event
        sim,runner = self.setup_sim()
        entered,release = Event(),Event()
        self.addCleanup(release.set)
        commit = sim.control.commit
        def delayed(*args):
            entered.set()
            release.wait(1)
            return commit(*args)
        sim.control.commit = delayed
        sim.until(entered.is_set)
        pending = runner.pending
        runner.abort.set()
        sim.until(lambda: runner.result)
        release.set()
        with self.assertRaises((ValueError,RuntimeError)):
            pending.result(1)
        self.assertFalse(sim.control.committed)

    def test_gripper_timeout(self):
        sim,runner = self.setup_sim(True)
        sim.until(lambda: runner.version==2)
        sim.advance(26)
        sim.until(lambda: runner.version==3)
        sim.t = runner.grip_deadline
        sim.until(lambda: runner.result)
        self.assertIn("gripper timeout",runner.result["reason"])
        self.assertEqual(sim.modules.calls,2)


class RTXTransport(unittest.TestCase):
    def test_realtime_history_through_http(self):
        import base64
        import cv2
        import numpy as np
        import threading
        from http.server import HTTPServer
        from urllib.request import build_opener, ProxyHandler
        from unittest.mock import patch
        from server.inference_server import Handler
        from server.vla_model import PickCubeModel
        from jetson.vla_client import infer
        from jetson.rdt_async import AsyncRDT
        from realtime import CAMERAS

        class Policy:
            manifest = {"instruction":"test"}
            resets = 0

            def reset(self, seed, **kwargs):
                self.resets += 1
                self.seed = seed
                self.prediction_state = dict(input_sha256={"qpos":"fixed"}, action_sampling=dict(
                    last_draw=dict(seed=seed, completed=True, draw_index=0, noise_sha256=str(seed))))
                prior = kwargs.get("prior_seed", 42)
                self.style_state = dict(z=[.2]*16,source="prior",prior_sampling=dict(seed=prior))

            def predict(self,qpos,previous,current):
                return np.column_stack((np.tile(qpos[:7],(64,1)),np.zeros(64)))

        policy = Policy()
        with patch.object(PickCubeModel,"_load_policy",return_value=policy):
            model = PickCubeModel(dict(source_path="/unused",checkpoint_path="/unused"))
        server = HTTPServer(("127.0.0.1",0),Handler)
        server.model = model
        threading.Thread(target=server.serve_forever,daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_port}/infer"
        client = AsyncRDT(lambda obs: infer(build_opener(ProxyHandler({})),url,obs,2))
        self.addCleanup(client.close)
        image = base64.b64encode(cv2.imencode(".png",np.zeros((384,384,3),np.uint8))[1]).decode()
        frame = dict.fromkeys(CAMERAS,image)
        for i in range(3):
            c = Context("t",str(i),str(i),1,"s",1,1,0,0)
            obs = dict(q=[0]*7,gripper_position_m=.04,state_id="s",instruction="test",
                       images=frame,image_history=[frame if i else None,frame],camera_order=CAMERAS)
            self.assertEqual(client.predict_async(obs,c).result(3).seed,42)
        self.assertEqual(policy.resets,1)
        server.seed_probe = True
        http = build_opener(ProxyHandler({}))
        with self.assertRaisesRegex(RuntimeError, "404"):
            infer(http,url,{},2)
        from jetson.rtx_probe import check_draw
        inputs, noises = {}, {}
        for action in (0,1):
            for prior in (0,1):
                def predict(payload):
                    answer = infer(http,url.replace("/infer","/probe"),
                                   dict(payload,probe_pair=[action,prior]),2)
                    check_draw(answer,[action,prior],0,inputs,noises)
                    with self.assertRaisesRegex(ValueError,"action noise"):
                        check_draw(answer,[action,prior],0,inputs,{(action,0):"different"})
                    return answer
                replay = AsyncRDT(predict)
                self.addCleanup(replay.close)
                ctx = replace(c,task_id=f"probe{action}{prior}")
                first = dict(obs,image_history=[None,frame])
                self.assertEqual(replay.predict_async(first,ctx).result(3).seed,prior)
                self.assertEqual(policy.seed,action)
                with self.assertRaisesRegex(ValueError,"changed within task"):
                    model.begin_task(ctx.task_id,probe_pair=(1-action,prior))
        self.assertEqual(policy.resets,5)


class ReadOnlyProbe(unittest.TestCase):
    def test_expired_grip_included_in_diagnostics_only(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from types import SimpleNamespace
        from jetson.buffers import StateBuffer, Feedback
        from jetson.check_sync import probe
        from realtime import CAMERAS
        states = StateBuffer()
        t = 500_000_000
        state = dict(progress_valid=True, arm_ns=t-1, grip_ns=t-120_000_000,
                     q=[0]*7, q_d=[0]*7, dq=[0]*7, q_command=[0]*7, O_T_EE=[0]*16,
                     gripper_width_m=.08, gripper_is_grasped=False, state_id="a",
                     run_id="r", executed_ns=0, accepted_steps=0, queue_version=1,
                     collision=False, stop_requested=False)
        states.push(Feedback.from_state(state, t))
        with self.assertRaises(TimeoutError):
            states.at(t)
        stamp = Mapping(0,1,0).stamp(t-101_000_000,"cam",t)
        images = {k:[SimpleNamespace(stamp=stamp)] for k in CAMERAS}
        stream = SimpleNamespace(states=states, now=lambda:t, index=1,
                                 images=SimpleNamespace(read=lambda *_:(images,{})),
                                 stop=SimpleNamespace(wait=lambda _:False))
        output = StringIO()
        with redirect_stdout(output), self.assertRaises(SystemExit):
            probe(stream,1)
        for token in ("grip_stale=1", "arm_stale=0", "valid=0/1", "image_over_100ms=1",
                      "grip_age_ms  n=1 p50=120.0"):
            self.assertIn(token,output.getvalue())

    def test_controller_timing_and_repeated_reads(self):
        from robot.robot_server import ControllerBridge
        from jetson.check_sync import ProbeStreams
        bridge = object.__new__(ControllerBridge)
        bridge._request = lambda _: "0.08 0 200 7 100 99"
        self.assertEqual(bridge.gripper_state(), (.04, False))
        probe = ProbeStreams(None, None, Mapping(0, 1, 0), {}, "test")
        state = dict(bridge.grip_timing, grip_ns=bridge.grip_ns, state_ready_ns=220)
        probe.record_state(state, 223)
        probe.record_state(state, 226)
        self.assertEqual(probe.timings["grip_cache"], [20, 20])
        self.assertEqual(probe.timings["response_delivery"], [3, 6])
        self.assertEqual(probe.timings["panda_grip_gap"], [100])
        self.assertEqual(probe.timings["panda_grip_read"], [99])
        probe.record_state(dict(state, grip_seq=9), 230)
        self.assertEqual(probe.skipped, 1)
        bridge._request = lambda _: "0.08 0 201"
        bridge.gripper_state()
        self.assertEqual(bridge.grip_timing, {})

    def test_adaptive_read_does_not_refresh_stale_measurement(self):
        from types import SimpleNamespace
        from jetson.check_sync import ProbeStreams
        state = dict(progress_valid=True, arm_ns=199_000_000, grip_ns=95_000_000,
                     q=[0]*7, q_d=[0]*7, dq=[0]*7, q_command=[0]*7, O_T_EE=[0]*16,
                     gripper_width_m=.08, gripper_is_grasped=False, state_id="a",
                     run_id="r", executed_ns=0, accepted_steps=0, queue_version=1,
                     collision=False, stop_requested=False)
        robot = SimpleNamespace(state=lambda:state.copy())
        stream = ProbeStreams(None,robot,Mapping(0,1,0),{},"test",lambda:200_000_000,
                              low_latency=True)
        self.assertEqual(stream.feedback(), .005)
        with self.assertRaises(TimeoutError):
            stream.states.at(stream.now())
        state["grip_ns"] = 195_000_000
        self.assertIsNone(stream.feedback())
        self.assertEqual(stream.states.at(stream.now()).grip.t_sample,195_000_000)

    def test_atomic_grab_availability(self):
        from jetson.buffers import ImageBuffer
        import numpy as np
        b = ImageBuffer(2)
        rgb = np.zeros((720,1280,3), np.uint8)
        m = Mapping(0,1,0)
        def frame(k, i):
            return k,1,i,"cal",m.stamp(i,k,10),rgb
        b.publish([frame("front",1),frame("wrist",1)],lambda:15)
        with self.assertRaises(ValueError):
            b.publish([frame("front",2),frame("wrist",1)],lambda:20)
        frames,_ = b.read(0,20)
        self.assertEqual(len(frames["front"]),1)
        self.assertEqual(frames["front"][0].stamp.t_available,15)

    def test_expiry_gap_includes_delivery_and_ignores_duplicate(self):
        from jetson.check_sync import ProbeStreams
        stream = ProbeStreams(None, None, Mapping(0, 1, 0), {}, "test")
        for sample, received in [(1, 2), (1, 102), (101, 107), (151, 155), (251, 251)]:
            stream.record_state(dict(grip_ns=sample*1_000_000), received*1_000_000)
        stream.record_state(dict(grip_ns=300_000_000), 420_000_000)
        stream.record_state(dict(grip_ns=421_000_000), 425_000_000)
        self.assertEqual(stream.timings["grip_unavailable"], [6_000_000, 74_000_000])

    def test_rtx_probe_resamples_and_preserves_history(self):
        from types import SimpleNamespace
        from threading import Event
        from jetson.rdt_async import AsyncRDT
        from jetson.rtx_probe import benchmark
        from realtime import CAMERAS
        now = [500_000_000]
        history = []
        def inspect(t):
            if t == 500_000_000:
                now[0] += 5_000_000
                return None, ("grip_stale",)
            return SimpleNamespace(fault="", state_id=str(t), q=[0]*7, gripper_position_m=.04), ()
        def read(start, end):
            frame = SimpleNamespace(stamp=Mapping(0,1,0).stamp(end,"cam",end),
                                    frame_id=end, rgb=str(end))
            return {k:[frame] for k in CAMERAS}, {}
        def predict(obs):
            history.append(obs["image_history"][0])
            self.assertEqual(obs["state_id"],str(now[0]))
            now[0] += 4*STEP
            return reply(obs)
        stream = SimpleNamespace(stop=Event(),now=lambda:now[0],
                                 states=SimpleNamespace(inspect_at=inspect),
                                 images=SimpleNamespace(read=read),
                                 cameras=SimpleNamespace(encode_frames=lambda group:group))
        model = AsyncRDT(predict)
        self.addCleanup(model.close)
        benchmark(stream, model, "test", 2)
        self.assertEqual(history,[None,dict.fromkeys(CAMERAS,"655000000")])

        from contextlib import redirect_stdout
        from io import StringIO
        history.clear()
        def overshoot(obs):
            result = predict(obs)
            if len(history) == 1:
                for row in result["actions"]:
                    row[7] = 1.003
            return result
        probe_model = AsyncRDT(overshoot)
        self.addCleanup(probe_model.close)
        output = StringIO()
        with redirect_stdout(output):
            benchmark(stream, probe_model, "test", 3)
        text = output.getvalue()
        self.assertIn("invalid_steps=64/64 raw_range=[1.003, 1.003]", text)
        self.assertIn("timed=3 gripper_rejected=1 valid_predictions=2", text)
        self.assertIn("warm_total_ms n=2", text)
        self.assertEqual(text.count("z_id="+probe_model.z_id),3)
        self.assertEqual([x is None for x in history], [True,False,False])


class StandardProbeTests(unittest.TestCase):
    def test_http_standard_only(self):
        import threading
        from http.server import HTTPServer
        from types import SimpleNamespace
        from urllib.request import build_opener, ProxyHandler
        import numpy as np
        from server.standard_inference_server import Handler
        from jetson.camera_capture import Cameras
        from jetson.rtx_probe import StandardProbe
        from jetson.vla_client import infer, _inference_status
        from realtime import CAMERAS
        from jetson.closed_loop import GripperRangeError

        histories = []
        def predict(images, q, instruction, metadata, history, grip):
            histories.append(history[0] is None)
            self.assertEqual(images["wrist"].shape, (384,384,3))
            return [[0.]*7 + [.7 if len(histories)==1 else 1.02] for _ in range(64)]
        server = HTTPServer(("127.0.0.1",0),Handler)
        server.model = SimpleNamespace(mode="standard-rdt-1b", expected_instruction="test",
            action_semantics="joint_delta_rad_plus_gripper", horizon=64, action_step_s=.05,
            predict=predict)
        threading.Thread(target=server.serve_forever,daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_port}/infer"
        http = build_opener(ProxyHandler({}))
        self.assertEqual(_inference_status(http,url)["horizon"],64)
        client = StandardProbe(lambda obs: infer(http,url,obs,2))
        self.addCleanup(client.close)
        cameras = Cameras(dict(config("camera"),pickcube_lossless=True),False)
        frame = cameras.encode_frames(dict.fromkeys(CAMERAS,np.zeros((720,1280,3),np.uint8)))
        ctx = Context("t","r","first",100,"s",0,0,0,0)
        obs = dict(images=frame,image_history=[None,frame],instruction="test",state_id="s",
                   q=[0]*7, gripper_position_m=.04)
        self.assertIn("first_grip=0.7",client.predict_async(obs,ctx).result(3))
        obs["image_history"][0] = frame
        with self.assertRaises(GripperRangeError):
            client.predict_async(obs,replace(ctx, request_id="second")).result(3)
        self.assertEqual(histories,[True,False])

    def test_reject_foreign_or_wrong_dimension(self):
        from jetson.vla_client import standard_actions
        result = reply(dict(id="a",task_id="t",context={},camera_order=[]))
        with self.assertRaises(ValueError):
            standard_actions(result,"a","t")
        result["model_mode"] = "standard-rdt-1b"
        with self.assertRaises(ValueError):
            standard_actions(result,"a","other")
        result["actions"][63].pop()
        with self.assertRaises(ValueError):
            standard_actions(result,"a","t")


class A033Diagnostics(unittest.TestCase):
    def test_native_constraints_independent_of_grip(self):
        from jetson.analyze_a033 import analyze
        cfg = config("robot")
        q = cfg["initial_q"]
        response = reply(dict(id="a", task_id="t", context={}, camera_order=[]))
        response["actions"] = [[0.]*7 + [1.01] for _ in range(64)]
        record = dict(id="a", task_id="t", observed_q=q, has_history=False, reply=response,
                      state=dict(q_d=q,dq=[0.]*7))
        result = analyze(record,cfg)
        self.assertEqual(result["native_rejection"],"")
        self.assertEqual(result["grip_invalid"],64)
        response["actions"][30][2] = .06
        result = analyze(record,cfg)
        self.assertEqual((result["peak_joint"],result["peak_step"]),(3,31))
        self.assertAlmostEqual(result["min_speed"],1.2)
        self.assertAlmostEqual(result["min_interior_accel"],24)
        self.assertIn("infeasible",result["native_rejection"])
        self.assertEqual(response["actions"][30][7],1.01)

    def test_fixed_replay_original_time_and_history(self):
        from types import SimpleNamespace
        from threading import Event
        from jetson.rdt_async import AsyncRDT
        from jetson.rtx_probe import benchmark
        from realtime import CAMERAS
        state = SimpleNamespace(state_id="1",q=[0]*7,q_d=[0]*7,dq=[0]*7,q_command=[0]*7,
            arm=None,grip=None,gripper_position_m=.04,is_grasped=False)
        pair = [dict.fromkeys(CAMERAS,SimpleNamespace(frame_id=i,stamp=None,rgb=str(i)))
                for i in (1,2)]
        stream = SimpleNamespace(stop=Event(),now=lambda:10**9,
                                 cameras=SimpleNamespace(encode_frames=lambda group:group))
        model = AsyncRDT(reply)
        self.addCleanup(model.close)
        records = []
        benchmark(stream,model,"test",2,records.append,frozen=(100,state,pair,0))
        self.assertEqual([len(r["frames"]) for r in records],[1,2])
        self.assertTrue(all(r["context"].t_obs==100 and r["replay"] for r in records))

    def test_parallel_png_matches_serial(self):
        from concurrent.futures import ThreadPoolExecutor
        from types import SimpleNamespace
        import numpy as np
        from jetson.camera_capture import Cameras
        from jetson.rtx_probe import encode_history
        from realtime import CAMERAS
        cameras = Cameras({"pickcube_lossless":True},False)
        groups = [{k: SimpleNamespace(rgb=np.full((720,1280,3),[i,j,225],np.uint8))
                   for j,k in enumerate(CAMERAS)} for i in (0,1)]
        serial = [cameras.encode_frames({k:v.rgb for k,v in g.items()}) for g in groups]
        with ThreadPoolExecutor(3) as pool:
            self.assertEqual(encode_history(pool,cameras,groups),serial)

    def test_seed_probe_preflight(self):
        from unittest.mock import patch
        from urllib.error import URLError
        from jetson.rtx_probe import check_service
        from common import config
        net = dict(server_ip="example.invalid",port=8000,timeout_s=2)
        with patch("jetson.rtx_probe.build_opener") as opener:
            opener.return_value.open.side_effect = URLError("Connection refused")
            with self.assertRaisesRegex(RuntimeError, "8002/status.*Connection refused.*--seed-probe"):
                check_service(net,seed_probe=True)
        status = dict(model_mode="pickcube",instruction=config("model")["instruction"],
                      horizon=64,action_interval_s=.05,seed_probe=False)
        with patch("jetson.rtx_probe._inference_status",return_value=status):
            with self.assertRaisesRegex(RuntimeError,"seed_probe=False"):
                check_service(net,seed_probe=True)
            self.assertTrue(check_service(net)[1].endswith(":8000/infer"))
            status["seed_probe"] = True
            self.assertTrue(check_service(net,seed_probe=True)[1].endswith(":8002/probe"))
