"""Read-only timing fixture. No guard, submission, motion or goal rendering."""
from concurrent.futures import ThreadPoolExecutor
from urllib.request import build_opener, ProxyHandler

import numpy as np

from common import config
from realtime import CAMERAS, Context, STEP, uid
from .closed_loop import GripperRangeError
from .rdt_async import AsyncRDT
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


def benchmark(stream, model, instruction, count):
    task, run = uid(), uid()
    last_frame = 0
    totals = []
    rejected = 0
    for i in range(count):
        t, f, groups, wait = sample(stream, i == 0, last_frame)
        last_frame = groups[-1]["front"].frame_id
        ctx = Context(task,run,uid(),t,f.state_id,0,0,0,0)
        images = [stream.cameras.encode_frames({k:v.rgb for k,v in g.items()}) for g in groups]
        obs = dict(state_id=f.state_id, q=f.q, gripper_position_m=f.gripper_position_m,
                   camera_order=CAMERAS, images=images[-1], image_history=([None]+images)[-2:],
                   instruction=instruction)
        sent = stream.now()
        pending = model.predict_async(obs,ctx)
        while not pending.done():
            if stream.stop.wait(.005):
                raise RuntimeError(f"capture failed: {stream.failure}")
        try:
            block = pending.result()
        except GripperRangeError as exc:
            # Only this read-only benchmark continues. No clipping or substitute block.
            rejected += 1
            tag = "" if isinstance(model, StandardProbe) else f"z_id={model.z_id} "
            result = f"{tag}REJECTED {exc}"
        else:
            result = block if isinstance(model, StandardProbe) else (
                f"z_id={block.z_id} grip_range=[{min(block.grip_intent)}, {max(block.grip_intent)}]")
        end = stream.now()
        totals.append((end-t)/1e6)
        print(f"request={i+1} frame={last_frame} wait_ms={wait/1e6:.1f} "
              f"encode_ms={(sent-t)/1e6:.1f} rtx_roundtrip_ms={(end-sent)/1e6:.1f} "
              f"total_ms={totals[-1]:.1f} H64x8 {result}", flush=True)
    print(f"timed={count} gripper_rejected={rejected} valid_predictions={count-rejected}")
    if len(totals)>1:
        p = np.percentile(totals[1:], [50,95,99])
        print(f"warm_total_ms n={count-1} p50={p[0]:.1f} p95={p[1]:.1f} p99={p[2]:.1f}")


def run(stream, net, count, *, standard=False):
    mode = "standard-rdt-1b" if standard else "pickcube"
    port = config("model_standard_rdt")["inference"]["port"] if standard else net["port"]
    url = f"http://{net['server_ip']}:{port}/infer"
    http = build_opener(ProxyHandler({}))
    status = _inference_status(http,url) or {}
    instruction = config("model")["instruction"]
    if (status.get("model_mode") != mode or status.get("instruction") != instruction
            or status.get("horizon") != 64 or status.get("action_interval_s") != .05):
        raise RuntimeError(f"check {url[:-6]}/status, expected {mode} H64 at 20 Hz and configured instruction")
    print(f"mode={mode} url={url} read_only=True", flush=True)
    timeout = _inference_timeout(status,net["timeout_s"])
    factory = StandardProbe if standard else AsyncRDT
    model = factory(lambda obs: infer(http,url,obs,timeout))
    try:
        benchmark(stream,model,instruction,count)
    finally:
        model.close()
