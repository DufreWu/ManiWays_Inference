"""One scheduling authority. Only the stop path may overtake a pending commit."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event
import time

from realtime import Context, GuardResult, HandoffPlan, STEP, uid, selection
from .buffers import IdleGripStale, STARTUP_GRIP_WAIT_NS


def handoff(block, snapshot, decision, grip, cfg):
    c = block.context
    if (not decision.allow_motion or decision.phase_version != c.phase_version
            or not snapshot.free or block.step_ns != STEP):
        raise ValueError("no capacity or permission")
    events = []
    committed = {e.event_id: e for e in snapshot.events}
    for e in grip.events:
        if e.event_id in committed:
            if committed[e.event_id] != e:
                raise ValueError("event id reused")
            continue
        if e.kind not in decision.allowed_grip:
            raise ValueError("unauthorized jaw event")
        if events and events[-1].row >= e.row:
            raise ValueError("unordered jaw events")
        committed[e.event_id] = e
        events.append(e)
    first, count, barrier = selection(c, events, grip.last_row, cfg["closed_loop_execution_window_steps"])
    return HandoffPlan(c, uid(), snapshot.handoff_ns, snapshot.deadline_ns, snapshot.boundary,
                       snapshot.prefix, first, block.q_abs[first-1:first-1+count], barrier, snapshot.stop_reserve_ns)


class Scheduler:
    def __init__(self, streams, control, model, observation, manager, task, cfg, log):
        self.streams, self.control, self.model = streams, control, model
        self.processor, self.manager, self.task = observation, manager, task
        self.cfg, self.log, self.now = cfg, log, streams.now
        self.worker = ThreadPoolExecutor(1)
        self.emergency = ThreadPoolExecutor(2)
        self.stop_worker = ThreadPoolExecutor(1)
        self.abort = Event()
        self.pending = self.ctx = self.decision = self.wait_grip = None
        self.stage, self.run_id = "idle", ""
        self.last_progress = -1
        self.max_latency = 0
        self.startup_wait = None
        self.alignment_wait = None
        self.seen = set()
        self.version = 0
        self.result = None
        self.beat, self.last_beat = None, 0
        self.grip_phase = -1
        self.age = int(cfg["closed_loop_max_observation_age_s"]*1e9)

    def record(self, name, **data):
        self.log(dict(t_ns=self.now(), task_id=self.task["task_id"], run_id=self.run_id,
                      request_id=self.ctx.request_id if self.ctx else "", stage=name, **data))

    def submit(self, stage, fn, *args):
        self.stage, self.pending = stage, self.worker.submit(fn, *args)
        self.sent = self.now()

    def stop(self, reason):
        if self.stage == "stop" or self.result:
            return
        self.abort.set()
        if self.pending:
            self.pending.cancel()
        self.stage, self.reason, self.sent = "stop", reason, self.now()
        self.pending = self.stop_worker.submit(self.control.request_stop, reason)
        self.record("stop_requested", reason=reason, decision=self.decision)

    def finish_approved(self, snapshot, reason):
        """Stop prefetching. The controller already owns the stationary-ended fallback."""
        if (not snapshot.stop_steps or snapshot.run_id != self.run_id
                or snapshot.queue_version != self.version or self.wait_grip
                or not self.decision.allow_motion or self.stage in ("commit","lookup","permit")):
            return self.stop(reason)
        if self.pending:
            self.pending.cancel()
        self.pending = self.ctx = None
        self.stage = "fallback"
        self.fallback_reason = reason
        self.fallback_deadline = snapshot.handoff_ns + snapshot.stop_steps*STEP + 100_000_000
        self.record("fallback", reason=reason, snapshot=snapshot)

    def tick(self):
        if self.result:
            return
        if self.stage == "stop":
            if not self.pending.done() and self.now()-self.sent < 1_000_000_000:
                return
            try:
                ack = self.pending.result(0)
                confirmed = ack["stop_confirmed"] is True
                self.record("stop_reply", reply=ack)
            except Exception as exc:
                self.record("stop_unconfirmed", error=str(exc))
                confirmed = False
            self.result = dict(reason=self.reason, stop="CONFIRMED" if confirmed else "UNKNOWN",
                               outcome=self.decision.outcome if self.decision else "UNVERIFIED")
            self.record("end", **self.result)
            return
        try:
            self.advance()
        except Exception as exc:
            self.stop(f"{self.stage} {type(exc).__name__} {exc}")

    def advance(self):
        t = self.now()
        if self.abort.is_set() or self.streams.failure:
            return self.stop(str(self.streams.failure or "operator"))
        if self.startup_wait is not None and t-self.startup_wait >= STARTUP_GRIP_WAIT_NS:
            return self.stop("initial gripper feedback timeout")
        try:
            f = self.streams.states.at(t)
        except IdleGripStale:
            if self.stage != "idle" or self.run_id or self.pending or self.decision is not None:
                raise
            if self.startup_wait is None:
                self.startup_wait = t
                self.record("initial_grip_wait")
            return
        if self.startup_wait is not None:
            self.record("initial_grip_fresh", elapsed_ns=t-self.startup_wait)
            self.startup_wait = None
        if f.fault:
            return self.stop(f.fault)
        s = f.snapshot
        if not s or (s.task_id, s.state_id, s.queue_version, s.executed_ns, s.accepted_steps,
                     s.run_id) != (self.task["task_id"], f.state_id, f.queue_version,
                                  f.executed_ns, f.accepted_steps, f.run_id):
            raise ValueError("feedback snapshot mismatch")
        if self.task.get("live") and self.run_id:
            if self.beat and self.beat.done():
                self.beat.result()
                self.beat = None
            if t-self.last_beat >= 300_000_000 and self.beat:
                raise TimeoutError("heartbeat timeout")
            if not self.beat and t-self.last_beat >= 100_000_000:
                self.beat = self.emergency.submit(self.control.heartbeat)
                self.last_beat = t
        # A queued success must not erase a timeout before the scheduler sees it.
        if self.wait_grip and t >= self.grip_deadline:
            return self.stop("gripper timeout")
        events = []
        for e in f.receipts:
            if e.task_id == s.task_id and e.run_id == self.run_id and e.receipt_id not in self.seen:
                if (self.stage in ("commit","lookup") and e.window_id == self.plan.window_id
                        and e.kind not in ("FAULT","CANCELLED")):
                    continue  # retain until the matching commit is reconciled
                self.seen.add(e.receipt_id)
                self.record("receipt", receipt=e, feedback_q=f.q, dq=f.dq, width_m=f.width_m,
                            is_grasped=f.is_grasped)
                if e.kind in ("FAULT","CANCELLED"):
                    return self.stop(e.result)
                if e.kind == "GRIP":
                    if not self.wait_grip or e.event_id != self.wait_grip.event_id:
                        continue
                    if (e.window_id != self.plan.window_id or e.queue_version != self.version
                            or e.t_ns >= self.grip_deadline):
                        return self.stop("invalid gripper receipt")
                    if e.result != "OK" or e.is_grasped != (self.wait_grip.kind == "close"):
                        return self.stop("gripper failed")
                    self.wait_grip = None
                events.append(e)
        d = self.manager.update(f, tuple(events), self.task["goal_xyz_m"], t)
        old, self.decision = self.decision, d
        if d.stop_reason:
            return self.stop(d.stop_reason)
        if self.stage == "fallback":
            if (old != d or s.queue_version != self.version or s.run_id != self.run_id
                    or not s.stop_steps or t >= self.fallback_deadline):
                return self.stop("fallback feedback invalid or expired")
            if s.state == "braked":
                self.record("fallback_complete", stop_executed_ns=s.stop_executed_ns)
                return self.stop(self.fallback_reason)
            return
        if old != d:
            self.record("decision", decision=d)
            if old and d.phase_version <= old.phase_version:
                raise ValueError("permission changed without increasing phase version")
            if old and ((self.pending and self.stage != "permit")
                        or (not d.allow_motion and s.state == "active" and not self.wait_grip)):
                return self.stop("phase changed during pending motion")
            if self.run_id and self.stage != "permit":
                self.submit("permit", self.control.permit, self.run_id, d)
        if self.ctx and self.stage not in ("commit","lookup") and (
                self.ctx.run_id != s.run_id or self.ctx.queue_version != s.queue_version):
            return self.stop("in-flight version invalidated")
        if self.ctx and t >= self.snap.deadline_ns:
            if self.stage in ("commit", "lookup"):
                return self.stop("commit confirmation deadline expired")
            return self.finish_approved(s,"continuation deadline expired")
        if self.pending:
            if (self.stage == "commit" and not self.pending.done()
                    and t-self.sent >= self.cfg["commit_timeout_ns"]):
                return self.query()
            if self.stage in ("lookup","begin","permit") and t-self.sent >= self.age:
                raise TimeoutError("control reply timeout")
            if not self.pending.done():
                return
            try:
                value = self.pending.result()
            except Exception as exc:
                if self.stage == "commit":
                    return self.query()
                if self.stage == "infer" and isinstance(exc, TimeoutError):
                    return self.finish_approved(s,"inference timeout")
                raise
            self.pending = None
            self.record(self.stage+"_done", elapsed_ns=t-self.sent)
            if self.stage == "begin":
                self.run_id, self.version = value
                self.last_progress = -1
                self.record("started")
            elif self.stage == "permit":
                if value < d.phase_version:
                    self.submit("permit", self.control.permit, self.run_id, d)
                elif value != d.phase_version:
                    raise ValueError("unexpected permit version")
            else:
                self.consume(value, s, d)
            if not self.pending and self.stage != "fallback":
                self.stage = "idle"
            return
        if self.alignment_wait is not None and t >= self.alignment_wait[1]:
            return self.finish_approved(s,"alignment deadline expired")
        if self.wait_grip or not d.allow_motion:
            return
        if not self.run_id or (s.run_id == self.run_id and s.state == "completed"):
            if self.run_id and (not s.events or d.phase_version <= self.grip_phase):
                return self.stop("no authorized successor")
            self.submit("begin", self.control.begin_run, s.task_id, self.run_id, d)
            return
        if s.run_id != self.run_id or s.queue_version < self.version:
            if t-self.sent >= self.age:
                raise TimeoutError("missing execution feedback")
            return  # wait for first feedback reflecting our receipt
        if s.queue_version != self.version:
            raise ValueError("unexpected queue change")
        if s.accepted_steps:
            lead = max(self.cfg["closed_loop_prefetch_steps"]*STEP, self.max_latency*5//4)
            if t >= s.deadline_ns:
                return self.finish_approved(s,"no continuation margin")
            if not s.free or s.remaining_ns > lead or s.executed_ns <= self.last_progress:
                return
            if s.executed_ns % STEP:
                if self.alignment_wait is None:
                    self.alignment_wait = (t, s.deadline_ns)
                    self.record("alignment_wait", executed_ns=s.executed_ns, deadline_ns=s.deadline_ns)
                return
            if self.alignment_wait is not None:
                self.record("aligned", elapsed_ns=t-self.alignment_wait[0], executed_ns=s.executed_ns)
                self.alignment_wait = None
        self.snap = s
        self.ctx = Context(s.task_id, s.run_id, uid(), t, f.state_id, s.queue_version,
                           d.phase_version, s.executed_ns, s.accepted_steps)
        self.last_progress = s.executed_ns
        self.record("sample", context=self.ctx, snapshot=s, feedback_q=f.q, arm=f.arm, grip=f.grip,
                    q_d=f.q_d, dq=f.dq, q_command=f.q_command, width_m=f.width_m,
                    is_grasped=f.is_grasped)
        self.sample = f
        self.submit("observe", self.processor.build, t, self.streams.images, self.streams.states,
                    dict(self.task, first=self.model.style is None, decision=d))

    def query(self):
        self.record("commit_uncertain", window_id=self.plan.window_id)
        self.stage, self.sent = "lookup", self.now()
        self.pending = self.emergency.submit(self.control.lookup, self.plan.window_id)

    def consume(self, value, s, d):
        c = self.ctx
        if not d.allow_motion or c.phase_version != d.phase_version or c.run_id != s.run_id:
            raise ValueError("stale phase or run")
        if self.stage in ("lookup", "commit"):
            if self.now() >= self.snap.deadline_ns:
                raise TimeoutError("commit confirmation deadline expired")
            if (not value or value.kind != "ACCEPTED" or value.queue_version != c.queue_version+1
                    or not c.t_obs <= value.t_ns < self.snap.deadline_ns
                    or s.queue_version not in (c.queue_version, value.queue_version)
                    or (value.task_id,value.run_id,value.window_id)
                    != (c.task_id,c.run_id,self.plan.window_id)):
                raise ValueError("unconfirmed commit")
            latency = self.now()-c.t_obs
            self.max_latency = max(self.max_latency, latency)
            self.version = value.queue_version
            self.record("accepted", receipt=value, latency_ns=latency)
            if self.plan.events:
                self.wait_grip, self.grip_phase = self.plan.events[0], d.phase_version
                self.grip_deadline = max(value.t_ns,self.plan.handoff_ns)+len(self.plan.targets)*STEP+self.cfg["grip_timeout_ns"]
            self.ctx = None
            return
        if c.queue_version != s.queue_version or not s.free:
            raise ValueError("plan changed")
        if self.stage == "observe":
            if tuple(value["q"]) != self.sample.q or value["gripper_position_m"] != self.sample.gripper_position_m:
                raise ValueError("observation is not the measured state")
            if self.task.get("live"):
                from common import config
                from .observation_manager import require_live_cameras
                require_live_cameras(value["camera_metadata"],config("camera"),.1)
            self.record("observation", frames=value["frame_ids"], diagnostics=value.get("diagnostics"))
            self.stage, self.sent = "infer", self.now()
            self.pending = self.model.predict_async(value, c)
        elif self.stage == "infer":
            if value.context != c:
                raise ValueError("foreign prediction")
            self.record("prediction", block=value)
            grip = self.manager.plan_grip(value, d, self.snap.events)
            # A receives every finite intent. Hardware stays gated pending jaw validation.
            if self.task.get("live"):
                if any(abs(g) > 1 for g in value.grip_intent):
                    raise ValueError("unvalidated hardware grip intent")
                for event in grip.events:
                    g = value.grip_intent[event.row-1]
                    if (g > self.cfg["gripper_close_threshold"] if event.kind == "close"
                            else g < self.cfg["gripper_open_threshold"]):
                        raise ValueError("hardware jaw event contradicts prediction")
            self.plan = handoff(value, self.snap, d, grip, self.cfg)
            self.record("plan", plan=self.plan)
            self.submit("prepare", self.control.prepare, self.plan)
        elif self.stage == "prepare":
            if isinstance(value, GuardResult) and value.verdict == "REJECT":
                return self.finish_approved(s, "REJECT "+value.reason)
            if (value.window_id != self.plan.window_id or value.boundary != self.plan.boundary
                    or self.now() >= value.expires_ns):
                raise ValueError("stale candidate")
            budget = (self.now()-c.t_obs)*5//4 + self.cfg["continuation_reserve_ns"]
            if not self.plan.events and budget >= len(self.plan.targets)*STEP:
                return self.finish_approved(s,"processing exceeds window budget")
            self.record("candidate", candidate=value)
            self.submit("commit", self.control.commit, value.candidate_id, c.queue_version, value.window_id)

    def run(self):
        try:
            while not self.result:
                self.tick()
                time.sleep(.002)
            return self.result
        except KeyboardInterrupt:
            self.stop("operator")
            while not self.result:
                self.tick()
                time.sleep(.002)
            return self.result
        finally:
            self.close()

    def close(self):
        if not self.result and self.stage != "stop":
            self.stop("scheduler exit")
        self.worker.shutdown(wait=False)
        self.emergency.shutdown(wait=False)
        self.stop_worker.shutdown(wait=False)
        self.model.close()
