"""Non-committing A033 checks. No transport, queue or hardware backend."""
from collections import Counter
import argparse
import json
from pathlib import Path
import time

from common import config
from realtime import Block, Boundary, CAMERAS, Context, Snapshot, TaskDecision, VERSION, unpack, vector
from robot.action_buffer import checked_command
from .maniways_h64_adapter import absolute_h64
from .mock_realtime import MockModules
from .rdt_async import style_identity, style_id
from .scheduler import handoff


def preview(block, state, cfg):
    """Treat each real observation as an independent hypothetical first window."""
    started = time.monotonic_ns()
    c = block.context
    if c.executed_ns or c.accepted_steps:
        raise ValueError("shadow requires an uncommitted observation")
    q, qd, dq = (vector(state[k]) for k in ("q","q_d","dq"))
    decision = TaskDecision("shadow",c.phase_version,True,())
    snap = Snapshot(c.task_id,c.run_id,c.queue_version,0,0,1,Boundary(qd),0,
                    c.t_obs+int(cfg["closed_loop_max_observation_age_s"]*1e9),
                    (),(),"idle",c.state_id,cfg["continuation_reserve_ns"])
    mock = MockModules(False)
    report = dict(executable=False, guard="mock", z_id=block.z_id,
                  stationary=max(map(abs,dq)) <= .005 and
                  max(abs(a-b) for a,b in zip(q,qd)) <= cfg["expected_state_tolerance_rad"],
                  outside_label_range=sum(abs(g)>1 for g in block.grip_intent))
    try:
        grip = mock.plan_grip(block,decision,())
        plan = handoff(block,snap,decision,grip,cfg)
        report.update(first_row=plan.first_row, target_count=len(plan.targets))
        result = mock.prepare(plan,plan.boundary,state,cfg["collision_scene"],decision)
        checked_command(plan,result,cfg,False)
        report["curve_check"] = "mock_pass"
    except ValueError as exc:
        report["curve_check"] = str(exc)
    report["check_ns"] = time.monotonic_ns()-started
    return report


def replay(records, cfg):
    styles, seen = {}, set()
    for row in records:
        ctx, reply = unpack(row["context"]), row["reply"]
        if (not isinstance(ctx,Context) or reply["context"] != row["context"]
                or reply["protocol"] != VERSION or tuple(reply["camera_order"]) != CAMERAS
                or (ctx.request_id,ctx.task_id) != (row["id"],row["task_id"])
                or (ctx.request_id,ctx.task_id) != (reply["id"],reply["task_id"])
                or vector(row["observed_q"]) != vector(row["state"]["q"])
                or (ctx.task_id,ctx.request_id) in seen):
            raise ValueError("invalid or duplicate shadow observation")
        seen.add((ctx.task_id,ctx.request_id))
        style = style_identity(reply)
        if styles.setdefault(ctx.task_id,style) != style:
            raise ValueError("shadow task style changed")
        targets = absolute_h64(reply,row["observed_q"])
        block = Block(ctx,tuple(x[:7] for x in targets),tuple(x[7] for x in targets),
                      style_id(style[0]),*style)
        yield dict(id=ctx.request_id,task_id=ctx.task_id,**preview(block,row["state"],cfg))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    with args.trace.open() as f:
        rows = list(replay((json.loads(s) for s in f if s.strip()),config("robot")))
    if not rows:
        parser.error("empty trace")
    if args.out:
        with args.out.open("x") as f:
            for row in rows:
                print(json.dumps(row,allow_nan=False),file=f)
    print(f"shadow={len(rows)} stationary={sum(r['stationary'] for r in rows)} "
          f"execution=disabled checks={dict(Counter(r['curve_check'] for r in rows))}")
