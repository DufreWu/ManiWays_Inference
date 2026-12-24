"""One ordered policy session per task. No queue or robot access."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from hashlib import sha256
from threading import Lock
import json

from realtime import Block, CAMERAS, VERSION, vector, wire
from .closed_loop import GripperRangeError, targets_from_deltas, validate_reply
from .maniways_h64_adapter import native_h64_actions


class AsyncRDT:
    def __init__(self, infer):
        self.infer = infer
        self.worker = ThreadPoolExecutor(1, thread_name_prefix="rdt")
        self.lock = Lock()
        self.pending = None
        self.task = None
        self.requests = set()
        self.style = None

    def predict_async(self, observation, context):
        with self.lock:
            if self.pending and not self.pending.done():
                raise RuntimeError("inference already in flight")
            if self.task not in (None, context.task_id) or context.request_id in self.requests:
                raise ValueError("foreign task or duplicate prediction")
            self.task = context.task_id
            self.requests.add(context.request_id)
            self.pending = self.worker.submit(self._predict, deepcopy(observation), context)
            return self.pending

    def _predict(self, obs, ctx):
        if obs["state_id"] != ctx.state_id or tuple(obs["camera_order"]) != CAMERAS:
            raise ValueError("observation identity or camera order mismatch")
        if set(obs["images"]) != set(CAMERAS) or len(obs["image_history"]) != 2:
            raise ValueError("invalid observations")
        if (obs["images"] != obs["image_history"][-1] or any(
                group is not None and set(group) != set(CAMERAS) for group in obs["image_history"])):
            raise ValueError("invalid view history")
        if (obs["image_history"][0] is None) != (self.style is None):
            raise ValueError("missing history allowed only on first task frame")
        q = vector(obs["q"])
        obs.update(id=ctx.request_id, task_id=ctx.task_id, robot_state_id=ctx.state_id,
                   protocol=VERSION, context=wire(ctx))
        reply = self.infer(obs)
        if (reply.get("protocol") != VERSION or reply.get("context") != wire(ctx)
                or tuple(reply.get("camera_order", ())) != CAMERAS or reply.get("model_mode") != "pickcube"):
            raise ValueError("wrong inference context, camera order or policy")
        native_h64_actions(reply)
        try:
            actions = validate_reply(reply, request_id=ctx.request_id, task_id=ctx.task_id, interval_s=.05)
        except GripperRangeError:
            # RTX already consumed this observation. Preserve history and verify
            # style even if the first prediction cannot produce a motion block.
            self._check_style(reply)
            raise
        self._check_style(reply)
        targets = targets_from_deltas(q, actions)
        return Block(ctx, tuple(vector(t[:7]) for t in targets), tuple(t[7] for t in targets),
                     self.z_id, *self.style)

    def _check_style(self, reply):
        z = vector(reply["style_z"], 16)
        style = reply["style"]
        identity = (z, style["source"], style.get("seed"), style.get("reference_id"))
        if (identity[1] not in ("prior","fixed","reference","reuse")
                or identity[1] == "prior" and type(identity[2]) is not int
                or identity[1] in ("reference","reuse") and not identity[3]):
            raise ValueError("incomplete style provenance")
        if self.style is not None and identity != self.style:
            raise ValueError("style z changed within task")
        self.style = identity
        self.z_id = sha256(json.dumps(z).encode()).hexdigest()[:16]

    def close(self):
        self.worker.shutdown(wait=False)
