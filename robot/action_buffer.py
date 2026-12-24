"""Non-RT owner of approved windows. The C++ queue alone consumes motion."""
from collections import deque
from dataclasses import replace
import time
import numpy as np

from realtime import (Boundary, Candidate, Grip, GuardResult, HandoffPlan, Receipt, Segment, Snapshot,
                      STEP, TaskDecision, uid, wire)
from .trajectory_planner import PlannedTrajectory, validate_trajectory
from .trajectory_safety import check_window


def checked_command(plan, approved, cfg, live):
    """Recheck the exact nominal curve and its alternative, stationary-ended suffix."""
    if (approved.verdict != "ACCEPT" or approved.events != plan.events
            or len(approved.curve) != len(plan.targets) or len(approved.stop) > 64):
        raise ValueError("expected approved window with matching events")
    if approved.stop and (plan.events or not approved.curve):
        raise ValueError("jaw requires a stationary boundary")
    knots = [plan.boundary]
    for i, seg in enumerate((*approved.curve, *approved.stop)):
        if not isinstance(seg, Segment) or seg.duration_ns != STEP:
            raise ValueError("trajectory timing changed")
        if i < len(plan.targets) and any(abs(a-b) > cfg["fit_max_error_rad"]+1e-12
                                         for a,b in zip(plan.targets[i],seg.end.q)):
            raise ValueError("fit exceeds configured tolerance")
        # Existing hardware protection applies to approved knots only.
        if live and any(abs(a-b) > cfg["max_delta_rad"] for a,b in zip(knots[-1].q,seg.end.q)):
            raise ValueError("joint delta exceeds limit")
        knots.append(seg.end)
    if len(knots) == 1:
        if any(plan.boundary.dq+plan.boundary.ddq) or not plan.events:
            raise ValueError("jaw requires a stationary boundary")
        return None
    tail = knots[len(plan.targets)]
    if bool(approved.stop) != any(tail.dq+tail.ddq):
        raise ValueError("moving tail requires a stop suffix and stationary tail must not drift")
    n = len(knots)-1
    dt = STEP/1e9
    curve = PlannedTrajectory(np.array(knots[0].q), np.array([k.q for k in knots[1:]]),
                              np.full(n,dt), np.arange(n)*dt, n*dt,
                              np.array([k.dq for k in knots]), np.array([k.ddq for k in knots]))
    if curve.duration_s > cfg["model_chunk_max_duration_s"]:
        raise ValueError("window duration exceeded")
    mode = "hardware" if live else "sim"
    validate_trajectory(curve, velocity_limit_rad_s=cfg["max_velocity_rad_s"]*.98,
                        acceleration_limit_rad_s2=cfg["max_acceleration_rad_s2"]*.98,
                        low=cfg[mode+"_min"], high=cfg[mode+"_max"])
    check_window(curve, cfg, live, inherited=plan.prefix[-1].end if plan.prefix else None)
    return dict(chunk_targets=curve.targets.tolist(), chunk_durations=curve.segment_duration_s.tolist(),
                chunk_velocities=curve.knot_velocity.tolist(), chunk_accelerations=curve.knot_acceleration.tolist(),
                gripper_events=[0]*(n-1)+[jaw_code(plan)], stop_steps=len(approved.stop))


def jaw_code(plan):
    return 0 if not plan.events else -1 if plan.events[0].kind == "close" else 1


class ActionBuffer:
    def __init__(self, backend, guard, task_id, log, clock=time.monotonic_ns):
        self.b, self.guard, self.now, self.log = backend, guard, clock, log
        self.live, self.cfg = backend.mode == "hardware", backend.cfg
        if not task_id or not backend.controller or backend.mode not in ("mock","hardware"):
            raise ValueError("requires task and queued controller")
        if self.live and (clock is not time.monotonic_ns or not getattr(guard,"hardware_ready",False)
                          or not backend.enable_motion or not backend.enable_model_chunk
                          or not backend.enable_hardware_closed_loop or not self.cfg["closed_loop_enabled"]
                          or not self.cfg["preserve_model_timing"] or not self.cfg["collision_scene"]
                          or not self.cfg["hardware_jerk_rad_s3"]):
            raise ValueError("hardware control disabled")
        backend._check_interval(.05)
        if backend.actions is not None or backend._queue_window_ids:
            raise ValueError("controller already owned")
        self.task_id, self.run_id = task_id, ""
        self.version = self.progress = 0
        self.history = deque(maxlen=128)
        self.receipts = deque(maxlen=128)
        self.windows, self.committed, self.event_ids = {}, {}, set()
        self.started, self.done = set(),set()
        self.requests = set()
        self.curve, self.jaw = (), ()
        self.stop_curve = ()
        self.stop_progress = 0
        self.braking = False
        self.decision = self.candidate = None
        self.grip_result = None
        self.age = int(self.cfg["closed_loop_max_observation_age_s"]*1e9)
        self.reserve = self.cfg["continuation_reserve_ns"]
        if self.reserve <= 0 or self.age <= 0:
            raise ValueError("missing stop reserve")
        backend.actions, backend.task_id = self, task_id

    def emit(self, kind, window="", **more):
        e = Receipt(self.task_id, self.run_id, window, self.version, kind,
                    more.pop("t_ns", self.now()), uid(), executed_ns=self.progress, **more)
        self.receipts.append(e)
        return e

    def poll_events(self):
        with self.b.lock:
            return tuple(self.receipts)

    def lookup(self, window):
        with self.b.lock:
            return self.committed.get(window)

    def snapshot_at(self, t_obs, state_id=None):
        with self.b.lock:
            for t, snap in reversed(self.history):
                if t <= t_obs and (state_id is None or snap.state_id == state_id):
                    return snap
            raise ValueError("no causal snapshot")

    def read(self):
        with self.b.lock:
            try:
                f, s = self.sample()
            except Exception as exc:
                self.emit("FAULT",result=str(exc))
                self.b.stop_requested.set()
                if self.live:
                    self.b.controller.signal_stop()
                raise
            return dict(f, snapshot=wire(s), receipts=wire(tuple(self.receipts)))

    def sample(self):
        b = self.b
        b._allow_motion()
        f = b.state()
        b._allow_motion()
        now = self.now()
        if not self.live:
            f.update(arm_ns=now,grip_ns=now,progress_ns=now)
        p = f.get("closed_loop", {})
        count = len(self.curve)
        x = f["executed_ns"]
        braking = p.get("braking",False)
        if p.get("stop_steps",0) != len(self.stop_curve) or (self.braking and not braking):
            raise ValueError("controller fallback mismatch")
        if braking:
            elapsed = f["stop_executed_ns"]
            if (not self.stop_curve or x != count*STEP
                    or not self.stop_progress <= elapsed <= len(self.stop_curve)*STEP):
                raise ValueError("inconsistent braking progress")
            self.stop_progress = elapsed
        if (not f["progress_valid"] or f["accepted_steps"] != count or x < self.progress
                or x > count*STEP or f["collision"]):
            raise ValueError("inconsistent controller timeline")
        status = p.get("state","idle")
        if status == "completed" and x != count*STEP:
            raise ValueError("incomplete execution")
        nominal_ns = f["progress_ns"]-self.stop_progress
        if x != self.progress:
            self.progress = x
            for w,(start,end) in self.windows.items():
                if (start < x or start == end == x) and w not in self.started:
                    self.started.add(w)
                    self.emit("STARTED", w, t_ns=nominal_ns-(x-start))
                if start < x <= end:
                    self.emit("PROGRESS", w, t_ns=nominal_ns)
                if end <= x and w not in self.done:
                    self.done.add(w)
                    self.emit("COMPLETED", w, t_ns=nominal_ns-(x-end))
        if braking:
            if not self.braking:
                self.braking = True
                self.candidate = None
                self.emit("BRAKING", t_ns=f["progress_ns"]-self.stop_progress)
            if status == "completed":
                if self.stop_progress != len(self.stop_curve)*STEP:
                    raise ValueError("incomplete fallback")
                status = "braked"
            else:
                status = "braking"
        if self.grip_result and self.grip_result.is_grasped and not f["gripper_is_grasped"]:
            raise ValueError("grasp lost")
        if (self.jaw and status == "completed" and not self.grip_result
                and f["grip_ns"] >= f["progress_ns"]):
            g = self.jaw[0]
            ok = f["gripper_is_grasped"] == (g.kind=="close")
            if g.kind == "open":
                ok = ok and f["gripper_width_m"] >= .079
            self.grip_result = self.emit("GRIP", self.jaw_window, event_id=g.event_id,
                        width_m=f["gripper_width_m"], is_grasped=f["gripper_is_grasped"],
                        t_ns=f["grip_ns"], result="OK" if ok else "FAILED")
        if self.grip_result:
            f.update(event_id=self.grip_result.event_id, result=self.grip_result.result)
        f.update(run_id=self.run_id,queue_version=self.version)
        handoff = nominal_ns+count*STEP-x if count else 0
        deadline = min(now+self.age,handoff-self.reserve) if count else now+self.age
        free = 0 if self.jaw or braking or status == "completed" else p.get("capacity",2)-p.get("depth",0)
        boundary = self.curve[-1].end if count else Boundary(f["q_d"])
        snap = Snapshot(self.task_id,self.run_id,self.version,x,count,free,boundary,handoff,
                        deadline,self.curve[x//STEP:],self.jaw,status,f["state_id"],self.reserve,
                        len(self.stop_curve),self.stop_progress)
        self.history.append((now,snap))
        return f,snap

    def permit(self, run_id, decision):
        with self.b.lock:
            self.b._allow_motion()
            if (not isinstance(decision, TaskDecision) or self.run_id != run_id or
                    self.decision and decision.phase_version <= self.decision.phase_version):
                raise ValueError("obsolete permission")
            self.decision, self.candidate = decision, None
            return decision.phase_version

    def begin_run(self, task_id, previous_run_id, decision):
        with self.b.lock:
            if (task_id != self.task_id or previous_run_id != self.run_id
                    or not isinstance(decision,TaskDecision) or not decision.allow_motion or decision.stop_reason
                    or self.decision and self.decision != decision):
                raise ValueError("invalid run permission")
            f,s = self.sample()
            self.tracking(f, True)
            if not self.run_id and self.b.controller.closed_loop_status()["state"] != "idle":
                raise ValueError("controller not idle")
            if self.run_id and (s.state != "completed" or not self.grip_result
                                or self.grip_result.result != "OK" or decision.phase_version <= self.jaw_phase
                                or f["gripper_is_grasped"] != self.grip_result.is_grasped):
                raise ValueError("run has not ended with verified grip")
            if self.b.controller._request("begin-run") != "ready":
                raise ValueError("controller not ready")
            self.b._queue_window_ids.clear()
            self.run_id, self.decision = uid(), decision
            self.version += 1
            self.curve, self.jaw, self.progress = (), (), 0
            self.stop_curve, self.stop_progress, self.braking = (), 0, False
            self.started, self.done, self.windows = set(),set(),{}
            self.candidate = self.grip_result = None
            self.emit("RUN")
            return self.run_id,self.version

    def tracking(self, f, stationary):
        tol = self.cfg["expected_state_tolerance_rad"]
        if (max(abs(x-y) for x,y in zip(f["q"],f["q_d"])) > (tol if stationary else .02)
                or stationary and max(map(abs,f["dq"])) > .005):
            raise ValueError("invalid tracking or moving start")

    def verify(self, plan):
        c = plan.context
        d = self.decision
        self.b._allow_motion()
        if (not d or not d.allow_motion or d.stop_reason or
            (c.task_id,c.run_id,c.queue_version,c.phase_version) !=
            (self.task_id,self.run_id,self.version,d.phase_version)):
            raise ValueError("stale task, run, phase or queue version")
        frozen = self.snapshot_at(c.t_obs,c.state_id)
        if ((frozen.run_id,frozen.queue_version,frozen.executed_ns,frozen.accepted_steps,
             frozen.boundary,frozen.prefix,frozen.handoff_ns,frozen.deadline_ns) !=
            (c.run_id,c.queue_version,c.executed_ns,c.accepted_steps,
             plan.boundary,plan.prefix,plan.handoff_ns,plan.deadline_ns)
             or plan.stop_reserve_ns != frozen.stop_reserve_ns
             or c.t_obs > self.now()+5_000_000 or frozen.remaining_ns != (plan.first_row-1)*STEP
             or len(plan.targets) > self.cfg["closed_loop_execution_window_steps"]):
            raise ValueError("invalid observation boundary")
        if plan.events:
            e, = plan.events
            if (not isinstance(e,Grip) or e.kind not in d.allowed_grip or e.event_id in self.event_ids
                    or e.row != plan.first_row+len(plan.targets)
                    or self.live and not self.cfg.get("_enable_timed_gripper")):
                raise ValueError("invalid jaw barrier")
        f,s = self.sample()
        if (not s.free or self.now() >= min(plan.deadline_ns,s.deadline_ns)
                or plan.window_id in self.committed or self.jaw):
            raise ValueError("commit expired, full or duplicate")
        if self.live and max(self.now()-f[k] for k in ("arm_ns","grip_ns")) > 100_000_000:
            raise ValueError("stale control measurement")
        self.tracking(f,not self.curve)
        if not self.curve and (not plan.targets or max(abs(a-b) for a,b in
                               zip(f["q_d"],plan.boundary.q)) > 1e-5):
            raise ValueError("missing or changed stationary start")
        return f

    def prepare(self, plan):
        if not isinstance(plan,HandoffPlan):
            raise ValueError("invalid handoff")
        with self.b.lock:
            f = self.verify(plan)
            decision = self.decision
            if plan.context.request_id in self.requests:
                raise ValueError("duplicate request")
            self.requests.add(plan.context.request_id)
        # No controller lock across A's fit, geometry checks or curve validation.
        approved = self.guard.prepare(plan,plan.boundary,f,self.cfg["collision_scene"],decision)
        if approved.verdict != "ACCEPT":
            if approved.verdict == "REJECT" and self.stop_curve:
                return GuardResult("REJECT", approved.reason)
            if approved.verdict != "REJECT":
                self.request_stop(approved.verdict+" "+approved.reason)
            raise ValueError(approved.verdict+" "+approved.reason)
        approved = replace(approved,curve=tuple(approved.curve),events=tuple(approved.events),stop=tuple(approved.stop))
        cmd = checked_command(plan,approved,self.cfg,self.live)
        token = Candidate(uid(),plan.window_id,plan.deadline_ns,plan.boundary)
        self.log(dict(stage="approved", t_ns=self.now(), task_id=self.task_id, run_id=plan.context.run_id,
                      request_id=plan.context.request_id, plan=plan, candidate=token, approved=approved))
        with self.b.lock:
            self.verify(plan)
            if self.candidate and self.candidate[0].expires_ns > self.now():
                raise ValueError("candidate pending")
            self.candidate = token,plan,approved,cmd
            return token

    def commit(self, candidate_id, expected_version, window_id):
        b = self.b
        with b.lock:
            if not self.candidate or self.version != expected_version:
                raise ValueError("unknown candidate or version")
            token,plan,approved,cmd = self.candidate
            if (token.candidate_id,token.window_id) != (candidate_id,window_id):
                raise ValueError("candidate mismatch")
            self.verify(plan)
            b._allow_motion()
            remaining = token.expires_ns - self.now()
            if remaining <= 0:
                raise TimeoutError("candidate expired during commit verification")
            deadline = token.expires_ns if self.live else time.monotonic_ns()+remaining
            if cmd:
                b.controller.queue_trajectory(cmd,list(plan.boundary.q),deadline)
                b._queue_window_ids.append(window_id)
                b._simulator_queue_endpoint = list(approved.curve[-1].end.q)
                if not self.live:
                    for _ in self.stop_curve:
                        b._simulator_queue_durations.pop()
                    b._simulator_queue_segments += len(approved.curve)+len(approved.stop)-len(self.stop_curve)
                    b._simulator_queue_durations.extend(cmd["chunk_durations"])
            elif b.controller._request(f"tail-event {jaw_code(plan)} {deadline}") != "armed":
                raise ValueError("missed jaw boundary")
            start = len(self.curve)*STEP
            self.stop_curve = approved.stop
            self.curve += approved.curve
            self.windows[window_id] = (start,len(self.curve)*STEP)
            if plan.events:
                self.jaw = plan.events
                self.jaw_window = window_id
                self.jaw_phase = self.decision.phase_version
                self.event_ids.add(plan.events[0].event_id)
            self.version += 1
            self.candidate = None
            self.committed[window_id] = self.emit("ACCEPTED",window_id)
            return self.committed[window_id]

    def request_stop(self, reason):
        b = self.b
        b.stop_requested.set()
        if self.live:
            b.controller.signal_stop()
        with b.lock:
            if not b.stop_confirmed:
                self.version += 1
                self.candidate = None
                self.emit("STOP_REQUESTED",result=reason)
                for w in self.windows.keys()-self.done:
                    self.emit("CANCELLED",w,result=reason)
                try:
                    b.stop_loop()
                except Exception as exc:
                    self.emit("FAULT",result=str(exc))
                    raise
                self.emit("STOPPED", result=reason)
            return dict(stop_confirmed=b.stop_confirmed, receipts=tuple(self.receipts))
