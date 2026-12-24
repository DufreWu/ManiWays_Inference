"""AirGoal wire contract. Common time is Panda CLOCK_MONOTONIC, in integer ns."""
from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
import math
import uuid
from typing import Protocol

STEP = 50_000_000
CAMERAS = ("front", "wrist", "left")
ZERO = (0.,) * 7
VERSION = 1
ABSOLUTE_H64 = "joint_position_rad_plus_gripper_intent"


def uid():
    return uuid.uuid4().hex


def integer(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"invalid {name}")
    return value


def vector(values, size=7):
    if len(values) != size or any(type(x) not in (int, float) or not math.isfinite(x) for x in values):
        raise ValueError(f"expected {size} finite numbers")
    return tuple(values)


@dataclass(frozen=True)
class Stamp:
    raw_ns: int
    source: str
    mapping_version: int
    error_ns: int
    t_sample: int
    t_available: int

    def __post_init__(self):
        for key in ("raw_ns", "mapping_version", "error_ns", "t_sample", "t_available"):
            integer(getattr(self, key), key)
        if not self.source or self.t_sample > self.t_available + self.error_ns:
            raise ValueError("invalid clock mapping")


@dataclass(frozen=True)
class Mapping:
    offset_ns: int
    version: int
    error_ns: int

    @classmethod
    def from_ping(cls, sent, remote, received, version):
        if received < sent:
            raise ValueError("reversed clock interval")
        return cls(remote - (sent+received)//2, version, (received-sent+1)//2)

    def stamp(self, raw, source, available):
        return Stamp(raw, source, self.version, self.error_ns, raw+self.offset_ns, available)


@dataclass(frozen=True)
class Context:
    task_id: str
    run_id: str
    request_id: str
    t_obs: int
    state_id: str
    queue_version: int
    phase_version: int
    executed_ns: int
    accepted_steps: int

    def __post_init__(self):
        for name in ("task_id", "run_id", "request_id", "state_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"missing {name}")
        for key in ("t_obs", "queue_version", "phase_version", "executed_ns", "accepted_steps"):
            integer(getattr(self, key), key)
        if self.executed_ns > self.accepted_steps*STEP:
            raise ValueError("progress exceeds accepted prefix")


@dataclass(frozen=True)
class TaskDecision:
    phase: str
    phase_version: int
    allow_motion: bool
    allowed_grip: tuple = ()
    stop_reason: str = ""
    outcome: str = "UNVERIFIED"

    def __post_init__(self):
        integer(self.phase_version, "phase version")
        if not self.phase or type(self.allow_motion) is not bool or any(
                g not in ("open", "close") for g in self.allowed_grip):
            raise ValueError("invalid task permission")
        object.__setattr__(self, "allowed_grip", tuple(self.allowed_grip))


@dataclass(frozen=True)
class Grip:
    event_id: str
    row: int  # 1-based prediction row; takes effect at the preceding boundary
    kind: str

    def __post_init__(self):
        if not self.event_id or not 1 <= integer(self.row, "row") <= 64 or self.kind not in ("open", "close"):
            raise ValueError("invalid grip event")


@dataclass(frozen=True)
class GripPlan:
    last_row: int
    events: tuple = ()


@dataclass(frozen=True)
class Boundary:
    q: tuple
    dq: tuple = ZERO
    ddq: tuple = ZERO

    def __post_init__(self):
        for key in ("q", "dq", "ddq"):
            object.__setattr__(self, key, vector(getattr(self, key)))


@dataclass(frozen=True)
class Segment:
    end: Boundary
    duration_ns: int = STEP

    def __post_init__(self):
        if not isinstance(self.end, Boundary) or not integer(self.duration_ns, "segment duration"):
            raise ValueError("invalid segment")


@dataclass(frozen=True)
class Snapshot:
    task_id: str
    run_id: str
    queue_version: int
    executed_ns: int
    accepted_steps: int
    free: int
    boundary: Boundary
    handoff_ns: int
    deadline_ns: int
    prefix: tuple
    events: tuple
    state: str
    state_id: str
    stop_reserve_ns: int = 0
    stop_steps: int = 0
    stop_executed_ns: int = 0

    @property
    def remaining_ns(self):
        return self.accepted_steps*STEP - self.executed_ns


@dataclass(frozen=True)
class Block:
    context: Context
    q_abs: tuple
    grip_intent: tuple
    z_id: str
    style_z: tuple
    source: str
    seed: int | None = None
    reference_id: str | None = None
    step_ns: int = STEP

    def __post_init__(self):
        if len(self.q_abs) != 64 or self.step_ns != STEP:
            raise ValueError("expected native H64 at 20 Hz")
        object.__setattr__(self, "q_abs", tuple(vector(q) for q in self.q_abs))
        object.__setattr__(self, "grip_intent", vector(self.grip_intent, 64))


@dataclass(frozen=True)
class HandoffPlan:
    context: Context
    window_id: str
    handoff_ns: int
    deadline_ns: int
    boundary: Boundary
    prefix: tuple
    first_row: int
    targets: tuple
    events: tuple
    stop_reserve_ns: int = 0

    def __post_init__(self):
        integer(self.stop_reserve_ns, "stop reserve")
        integer(self.handoff_ns, "handoff")
        integer(self.deadline_ns, "deadline")
        if not self.window_id or not 1 <= integer(self.first_row, "first row") <= 64:
            raise ValueError("invalid handoff")
        object.__setattr__(self, "targets", tuple(vector(q) for q in self.targets))
        object.__setattr__(self, "prefix", tuple(self.prefix))
        object.__setattr__(self, "events", tuple(self.events))
        if self.first_row+len(self.targets) > 65 or not (self.targets or self.events):
            raise ValueError("invalid selection")


@dataclass(frozen=True)
class GuardResult:
    verdict: str
    reason: str = ""
    curve: tuple = ()
    events: tuple = ()
    stop: tuple = ()  # checked braking suffix; empty only at a stationary endpoint


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    window_id: str
    expires_ns: int
    boundary: Boundary


@dataclass(frozen=True)
class Receipt:
    task_id: str
    run_id: str
    window_id: str
    queue_version: int
    kind: str
    t_ns: int
    receipt_id: str
    event_id: str = ""
    result: str = ""
    width_m: float | None = None
    is_grasped: bool | None = None
    executed_ns: int = 0


class ObservationProcessor(Protocol):
    def build(self, t_obs, images, states, task) -> dict: ...


class TaskManager(Protocol):
    def update(self, feedback, events, goal, time) -> TaskDecision: ...
    def plan_grip(self, prediction, decision, committed_events) -> GripPlan: ...


class TrajectoryGuard(Protocol):
    def prepare(self, plan, boundary, feedback, scene, decision) -> GuardResult: ...


# Explicit allowlist, no class names resolved from the network.
_TYPES = {c.__name__: c for c in (Context, TaskDecision, Grip, Boundary, Segment, Snapshot,
                                    HandoffPlan, GuardResult, Candidate, Receipt, Stamp, Block)}


def wire(value):
    if is_dataclass(value):
        return dict(_type=type(value).__name__, **{f.name: wire(getattr(value, f.name)) for f in fields(value)})
    if isinstance(value, dict):
        return {k: wire(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [wire(v) for v in value]
    return value


def unpack(value):
    if isinstance(value, list):
        return tuple(unpack(x) for x in value)
    if not isinstance(value, dict):
        return value
    args = {k: unpack(v) for k, v in value.items() if k != "_type"}
    return _TYPES[value["_type"]](**args) if "_type" in value else args


def selection(context, events, last_row, window):
    """Return one-based first arm row, count and the terminal jaw barrier."""
    skip, frac = divmod(context.accepted_steps*STEP-context.executed_ns, STEP)
    if frac or skip >= 64:
        raise ValueError("unaligned or exhausted prediction")
    if not 0 <= integer(last_row, "last allowed row") <= 64:
        raise ValueError("invalid motion permission")
    end = min(last_row, skip+window, 64)
    barrier = ()
    for event in events:
        if event.row <= skip:
            raise ValueError("unmatched overlapping gripper event")
        if event.row-1 <= end:
            end = event.row-1
            barrier = (event,)
            break
    if end < skip or (end == skip and not barrier):
        raise ValueError("no permitted continuation")
    return skip+1, end-skip, barrier


CONTROL_OPS = ("read", "begin_run", "permit", "prepare", "commit", "lookup", "poll_events",
               "request_stop", "snapshot_at")
