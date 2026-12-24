"""Read-only timing fixture. No guard, submission, motion or goal rendering."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
from urllib.request import build_opener, ProxyHandler

import numpy as np

from common import config
from realtime import CAMERAS, Context, STEP, uid
from .closed_loop import GripperRangeError
from .grip_diagnostics import grip_labels, grip_summary
from .rdt_async import AsyncRDT
from .realtime_log import Journal
from .vla_client import _inference_status, _inference_timeout, infer, standard_actions


class StandardProbe:
    """Benchmark only. Returns diagnostic text, never an executable block."""
    def __init__(self, request):
        self.request = request
        self.worker = ThreadPoolExecutor(1)

    def predict_async(self, obs, ctx):
        return self.worker.submit(self._predict, obs, ctx)

    def _predict(self, obs, ctx):
        reply = self.request(dict(obs, id=ctx.request_id, task_id=ctx.task_id,
                                  robot_state_id=ctx.state_id))
        actions = standard_actions(reply, ctx.request_id, ctx.task_id)
        grip = [row[7] for row in actions]
        return (f"first_delta={actions[0][:7]} first_grip={grip[0]} "
                f"grip_range=[{min(grip)}, {max(grip)}]")

    def close(self):
        self.worker.shutdown(wait=False)


def sample(stream, first, last_frame):
    """Use complete published grabs for transport benchmarking only."""
    start = stream.now()
    while not stream.stop.is_set():
        t = stream.now()
        if t-start >= 1_000_000_000:
            raise TimeoutError("no fresh read-only observation in 1 s")
        state, issues = stream.states.inspect_at(t)
        if state and state.fault:
            raise RuntimeError(state.fault)
        if issues and issues not in (("grip_stale",), ("no_causal",)):
            raise TimeoutError(str(issues))
        if not issues:
            groups = []
            for cutoff in ([t] if first else [t-STEP, t]):
                frames, _ = stream.images.read(cutoff-100_000_000, cutoff)
                group = {k:next((f for f in reversed(frames[k])
                                 if f.stamp.t_available <= cutoff), None) for k in CAMERAS}
                if not all(group.values()):
                    break
                stamps = [f.stamp.t_sample for f in group.values()]
                if max(stamps)-min(stamps) > 40_000_000:
                    break
                groups.append(group)
            if (len(groups) == (1 if first else 2)
                    and all(groups[-1][k].frame_id > last_frame for k in CAMERAS)
                    and (first or all(groups[0][k].frame_id < groups[1][k].frame_id for k in CAMERAS))):
                return t, state, groups, t-start
        stream.stop.wait(.001)
    raise RuntimeError(f"capture stopped: {stream.failure}")


def benchmark(stream, model, instruction, count, record=None, *, frozen=None, shadow=False):
    with ThreadPoolExecutor(3, thread_name_prefix="png") as pool:
        return _benchmark(stream, model, instruction, count, record, frozen, pool, shadow)


def encode_history(pool, cameras, groups):
    # Submit both time steps together, collect in protocol order regardless of completion.
    jobs = [{k: pool.submit(cameras.encode_frames, {k: group[k].rgb}) for k in CAMERAS}
            for group in groups]
    return [{k: job.result()[k] for k, job in group.items()} for group in jobs]


def _benchmark(stream, model, instruction, count, record, frozen, pool, shadow):
    task, run = uid(), uid()
    last_frame = 0
    totals = []
    shadow_totals = []
    rejected = 0
    out_of_range = 0
    labels = Counter()
    cfg = config("robot")
    for i in range(count):
        if frozen is None:
            t, f, groups, wait = sample(stream, i == 0, last_frame)
        else:
            t, f, pair, _ = frozen
            groups = pair if i else pair[-1:]
            wait = 0
        last_frame = groups[-1]["front"].frame_id
        ctx = Context(task,run,uid(),t,f.state_id,0,0,0,0)
        started = t if frozen is None else stream.now()
        images = encode_history(pool, stream.cameras, groups)
        obs = dict(state_id=f.state_id, q=f.q, gripper_position_m=f.gripper_position_m,
                   camera_order=CAMERAS, images=images[-1], image_history=([None]+images)[-2:],
                   instruction=instruction)
        sent = stream.now()
        pending = model.predict_async(obs,ctx)
        while not pending.done():
            if stream.stop.wait(.005):
                raise RuntimeError(f"capture failed: {stream.failure}")
        failure = ""
        try:
            block = pending.result()
        except GripperRangeError as exc:
            if not isinstance(model, StandardProbe):
                raise
            rejected += 1
            failure = str(exc)
            result = f"REJECTED {exc}"
        else:
            result = block if isinstance(model, StandardProbe) else (
                f"z_id={block.z_id} grip_range=[{min(block.grip_intent)}, {max(block.grip_intent)}]")
            if not isinstance(model, StandardProbe):
                raw_grip = block.grip_intent
        end = stream.now()
        if not isinstance(model, StandardProbe):
            classes = grip_labels(raw_grip, cfg)
            labels.update(classes)
            invalid = classes.count("above")+classes.count("below")
            if invalid:
                out_of_range += 1
                result += f" outside_label_range={invalid}/64"
        totals.append((end-started)/1e6)
        extra = {}
        if shadow:
            from .shadow import preview
            check = preview(block,dict(q=f.q,q_d=f.q_d,dq=f.dq),cfg)
            check["total_ns"] = stream.now()-started
            shadow_totals.append(check["total_ns"]/1e6)
            result += f" shadow={check['curve_check']} stationary={check['stationary']}"
            extra["shadow"] = check
        if record:
            record(dict(id=ctx.request_id, task_id=task, context=ctx, observed_q=f.q,
                        state=dict(q=f.q, q_d=f.q_d, dq=f.dq, q_command=f.q_command,
                                   arm=f.arm, grip=f.grip, gripper_position_m=f.gripper_position_m,
                                   gripper_is_grasped=f.is_grasped),
                        frames=[{k:(v.frame_id,v.stamp) for k,v in g.items()} for g in groups],
                        has_history=i>0, replay=frozen is not None, wait_ns=wait, encode_ns=sent-started, roundtrip_ns=end-sent,
                        total_ns=end-started, rejection=failure, **extra))
        print(f"request={i+1} frame={last_frame} wait_ms={wait/1e6:.1f} "
              f"encode_ms={(sent-started)/1e6:.1f} rtx_roundtrip_ms={(end-sent)/1e6:.1f} "
              f"total_ms={totals[-1]:.1f} H64x8 {result}", flush=True)
    if isinstance(model, StandardProbe):
        print(f"timed={count} gripper_rejected={rejected} valid_predictions={count-rejected}")
    else:
        print(f"timed={count} raw_h64={count} grip_out_of_range_blocks={out_of_range} execution=disabled")
        print(grip_summary(labels))
    if shadow_totals:
        p = np.percentile(shadow_totals,[50,95,99])
        print(f"shadow_ms n={count} p50={p[0]:.1f} p95={p[1]:.1f} p99={p[2]:.1f}")
    if len(totals)>1:
        p = np.percentile(totals[1:], [50,95,99])
        print(f"warm_total_ms n={count-1} p50={p[0]:.1f} p95={p[1]:.1f} p99={p[2]:.1f}")


def check_draw(reply, pair, index, inputs, noises):
    state = reply["prediction_state"]
    draw = state["action_sampling"]["last_draw"]
    digest = state["input_sha256"]
    noise = draw.get("effective_noise_sha256", draw["noise_sha256"])
    if (reply.get("probe_pair") != pair or reply["style"]["source"] != "prior"
            or reply["style"]["seed"] != pair[1] or draw["seed"] != pair[0]
            or draw["completed"] is not True or draw["draw_index"] != index
            or not digest or not noise):
        raise ValueError("seed probe provenance mismatch")
    if inputs is not None and inputs.setdefault(index > 0, digest) != digest:
        raise ValueError("frozen policy input changed")
    if noises.setdefault((pair[0], index), noise) != noise:
        raise ValueError("action noise changed at fixed seed and draw")


def check_service(net, *, standard=False, seed_probe=False):
    mode = "standard-rdt-1b" if standard else "pickcube"
    port = config("model_standard_rdt")["inference"]["port"] if standard else net["port"]
    if seed_probe:
        if standard:
            raise ValueError("seed probe requires A033")
        port = 8002
    url = f"http://{net['server_ip']}:{port}/infer"
    http = build_opener(ProxyHandler({}))
    hint = " On RTX run: python3 -m server.inference_server --seed-probe" if seed_probe else ""
    try:
        status = _inference_status(http, url, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(f"{exc}.{hint}") from exc
    if not isinstance(status, dict):
        raise RuntimeError(f"invalid status response from {url[:-6]}/status")
    if status.get("seed_probe", False) is not seed_probe:
        raise RuntimeError(f"{url[:-6]}/status returned seed_probe={status.get('seed_probe')!r}, "
                           f"expected {seed_probe}.{hint}")
    if seed_probe:
        url = url.rsplit("/", 1)[0] + "/probe"
    instruction = config("model")["instruction"]
    if (status.get("model_mode") != mode or status.get("instruction") != instruction
            or status.get("horizon") != 64 or status.get("action_interval_s") != .05):
        raise RuntimeError(f"check {url[:-6]}/status, expected {mode} H64 at 20 Hz and configured instruction")
    return http, url, instruction, _inference_timeout(status, net["timeout_s"])


def run(stream, net, count, *, standard=False, trace=None, replay_tasks=None, seed_probe=False,
        service=None, audit_dir=None, shadow=False):
    if shadow and (standard or not trace or replay_tasks):
        raise ValueError("shadow requires fresh A033 trace")
    if seed_probe and (standard or (replay_tasks is not None and (replay_tasks != 4 or count < 2))):
        raise ValueError("expected four frozen A033 tasks with history")
    http, url, instruction, timeout = service or check_service(net, standard=standard, seed_probe=seed_probe)
    mode = "standard-rdt-1b" if standard else "pickcube"
    print(f"mode={mode} url={url} read_only=True", flush=True)
    factory = StandardProbe if standard else AsyncRDT
    # Only one request is outstanding. Keep its original reply, even for
    # finite gripper overshoot, and write after timing, outside the worker.
    replies = {}

    inputs, noises = ({} if replay_tasks else None), {}

    def request(obs):
        nonlocal draw_index
        if seed_probe:
            obs = dict(obs, probe_pair=pair)
        reply = infer(http, url, obs, timeout)
        if seed_probe:
            check_draw(reply, pair, draw_index, inputs, noises)
            if audit_dir and pair == [0, 0] and draw_index == 1:
                from .a033_audit import export
                export(audit_dir, obs, reply)
            draw_index += 1
        if trace:
            replies[obs["id"]] = reply
        return reply

    with (Journal(trace) if trace else nullcontext()) as log:
        def record(row):
            log(dict(row, reply=replies.pop(row["id"])))
        frozen = sample(stream, False, 0) if replay_tasks else None
        styles = {}
        for index in range(replay_tasks or 1):
            if seed_probe:
                draw_index = 0
                pair = [index % 2, index // 2]
                print(f"action_seed={pair[0]} prior_seed={pair[1]}")
            if frozen:
                print(f"fixed_input_replay task={index+1}/{replay_tasks}", flush=True)
            with closing(factory(request)) as model:
                benchmark(stream, model, instruction, count, record if trace else None, frozen=frozen, shadow=shadow)
                if seed_probe and styles.setdefault(pair[1], model.style[0]) != model.style[0]:
                    raise ValueError("style changed with action seed at fixed prior")
