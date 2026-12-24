"""Offline developer fixture. No sockets, cameras, weights or hardware mode."""
import argparse
from threading import Event
import time
import numpy as np

from common import ROOT, config
from realtime import (Boundary, CAMERAS, Grip, GripPlan, GuardResult, Mapping, Segment, STEP,
                      TaskDecision, uid)
from robot.action_buffer import ActionBuffer
from robot.robot_server import RobotBackend
from .buffers import Feedback, ImageBuffer, StateBuffer
from .rdt_async import AsyncRDT
from .scheduler import Scheduler


class MockModules:
    hardware_ready = False

    def __init__(self, close):
        self.close, self.calls = close, 0
        self.decision = TaskDecision("approach",1,True,("close",))

    def build(self, t, images, states, task):
        f = states.at(t)
        frames,_ = images.read(t-STEP,t)
        ids = [[frames[k][i].frame_id for k in CAMERAS] for i in
               ((-1,) if task["first"] else (-2,-1))]
        groups = [dict(zip(CAMERAS,map(str,row))) for row in ids]
        return dict(state_id=f.state_id, q=f.q, gripper_position_m=f.gripper_position_m,
                    images=groups[-1], image_history=([None]+groups)[-2:], camera_order=CAMERAS,
                    frame_ids=ids, diagnostics=dict(sample_ns=[x.stamp.t_sample for x in frames["front"]],
                                                   age_ns=t-frames["front"][-1].stamp.t_sample))

    def infer(self, obs):
        self.calls += 1
        close = self.close and self.calls == 2
        return dict(id=obs["id"],task_id=obs["task_id"],context=obs["context"],protocol=1,
                    model_mode="pickcube", camera_order=CAMERAS, horizon=64, action_interval_s=.05,
                    type="joint_delta_rad_plus_gripper",action_semantics="joint_delta_rad_plus_gripper",
                    units=["rad"]*7+["normalized"],joint_order=[f"J{i}" for i in range(1,8)],
                    style_z=[.1]*16,style=dict(source="prior",seed=4),
                    actions=[[.00001]+[0]*6+[-1 if close and i>=6 else 0] for i in range(64)])

    def plan_grip(self, prediction, decision, committed_events):
        if prediction.grip_intent[6] == -1:
            return GripPlan(6,(Grip("mock-close",7,"close"),))
        return GripPlan(64)

    def update(self, feedback, events, goal, time):
        if any(e.kind=="ACCEPTED" for e in events) and feedback.snapshot.events:
            self.decision = TaskDecision("wait",2,False)
        if any(e.kind=="GRIP" and e.event_id=="mock-close" and e.is_grasped for e in events):
            self.decision = TaskDecision("carry",3,True)
        if self.decision.phase=="carry" and not feedback.is_grasped:
            return TaskDecision("lost",4,False,stop_reason="grasp lost")
        return self.decision

    def prepare(self, plan, *args):
        return GuardResult("ACCEPT",curve=tuple(Segment(Boundary(q)) for q in plan.targets),
                           events=plan.events)


class Simulation:
    failure = None

    def __init__(self, close, log):
        self.t, self.images, self.states = 100*STEP, ImageBuffer(4), StateBuffer()
        self.modules = MockModules(close)
        self.resume = Event()
        self.serials = config("camera")["serial_numbers"]
        self.cfg = dict(config("robot"),closed_loop_execution_window_steps=32,
                        closed_loop_prefetch_steps=6,_simulator_time_scale=10000)
        self.backend = RobotBackend("mock",self.cfg,executable=ROOT/"build/franka_controller",robot_ip="-")
        task = dict(task_id=uid(),goal_xyz_m=(.4,.1,.2))
        self.control = ActionBuffer(self.backend,self.modules,task["task_id"],log,self.now)
        self.scheduler = Scheduler(self,self.control,AsyncRDT(self.modules.infer),self.modules,
                                   self.modules,task,self.cfg,log)
        self.frame()

    def now(self):
        return self.t

    def frame(self):
        pixels = np.full((720,1280,3),(self.t//STEP)%256,np.uint8)
        for k in CAMERAS:
            self.images.push(k,self.serials[k],self.t//STEP,"mock",
                             Mapping(0,1,0).stamp(self.t,k,self.t),pixels)

    def tick(self):
        if self.scheduler.stage != "stop":
            self.states.push(Feedback.from_state(self.control.read(),self.t))
        self.scheduler.tick()
        time.sleep(.001)

    def until(self, condition):
        for _ in range(500):
            if condition():
                return
            if self.scheduler.result:
                raise RuntimeError(self.scheduler.result)
            self.tick()
        raise TimeoutError(self.scheduler.stage)

    def advance(self, steps):
        for i in range(steps):
            self.backend.next_queued_segment()
            self.t += STEP
            if i >= steps-2:
                self.frame()
            self.tick()

    def moving_guard(self, plan, *_):
        # Synthetic C² join and a separately checked brake. Never used on hardware.
        knots = [Segment(Boundary(q)) for q in plan.targets]
        if plan.events:
            return GuardResult("ACCEPT",curve=tuple(knots),events=plan.events)
        q = knots[-1].end.q
        knots[-1] = Segment(Boundary(q,(.0001,)*7,(.001,)*7))
        brake = Segment(Boundary(tuple(x+.00001 for x in q)))
        return GuardResult("ACCEPT",curve=tuple(knots),stop=(brake,))

    def continuous(self, windows):
        if windows < 1 or self.modules.close:
            raise ValueError("expected positive windows without jaw fixture")
        self.modules.prepare = self.moving_guard
        self.until(lambda: self.scheduler.version == 2)
        for i in range(1,windows):
            self.advance(26 if i==1 else 32)
            self.until(lambda: self.scheduler.version == i+2)
        # Refuse the next window, leaving the last approved fallback armed.
        self.modules.prepare = lambda *a: GuardResult("REJECT","end of mock input")
        self.advance(26 if windows == 1 else 32)
        self.until(lambda: self.scheduler.stage == "fallback")
        self.advance(7)
        self.until(lambda: self.scheduler.result)
        if (len(self.control.committed) != windows or self.control.progress != windows*32*STEP
                or self.control.stop_progress != STEP or self.scheduler.result["stop"] != "CONFIRMED"
                or self.backend.q != list(self.control.stop_curve[-1].end.q)):
            raise RuntimeError("continuous mock verification failed")
        return self.scheduler.result

    def run(self):
        self.until(lambda: self.scheduler.version==2)
        def delayed(obs):
            if not self.resume.wait(2):
                raise TimeoutError("fixture inference timeout")
            return self.modules.infer(obs)
        self.scheduler.model.infer = delayed
        self.advance(26)
        self.until(lambda: self.scheduler.stage=="infer")
        self.advance(4)
        self.resume.set()
        self.until(lambda: self.scheduler.version==3)
        self.advance(2)
        if self.modules.close:
            self.until(lambda: self.scheduler.version==5)
        else:
            self.advance(1)
        self.scheduler.stop("simulation complete")
        self.until(lambda: self.scheduler.result)
        return self.scheduler.result

    def close(self):
        self.resume.set()
        try:
            if not self.scheduler.result:
                self.scheduler.stop("simulation shutdown")
                self.until(lambda: self.scheduler.result)
        finally:
            self.scheduler.close()
            self.backend.close()


if __name__ == "__main__":
    from .realtime_log import Journal
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--close",action="store_true")
    parser.add_argument("--windows", type=int, help="stress moving handoffs and final fallback")
    args = parser.parse_args()
    with Journal(ROOT/"build"/(uid()+".jsonl")) as log:
        sim = Simulation(args.close,log)
        try:
            print(sim.run() if args.windows is None else sim.continuous(args.windows),log.path)
        finally:
            sim.close()
