"""One ordered policy session per task. No queue or robot access."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from hashlib import sha256
from threading import Lock
import json

from realtime import ABSOLUTE_H64, Block, CAMERAS, VERSION, vector, wire
from .maniways_h64_adapter import absolute_h64


def style_identity(reply):
    z = vector(reply["style_z"], 16)
    style = reply["style"]
    identity = (z, style["source"], style.get("seed"), style.get("reference_id"))
    if (identity[1] not in ("prior","fixed","reference","reuse")
            or identity[1] == "prior" and type(identity[2]) is not int
            or identity[1] in ("reference","reuse") and not identity[3]):
        raise ValueError("incomplete style provenance")
    return identity


def style_id(z):
    return sha256(json.dumps(z).encode()).hexdigest()[:16]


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
                   protocol=VERSION, context=wire(ctx), requested_action_semantics=ABSOLUTE_H64)
        reply = self.infer(obs)
        if (reply.get("protocol") != VERSION or reply.get("context") != wire(ctx)
                or tuple(reply.get("camera_order", ())) != CAMERAS or reply.get("model_mode") != "pickcube"):
            raise ValueError("wrong inference context, camera order or policy")
        if reply.get("id") != ctx.request_id or reply.get("task_id") != ctx.task_id:
            raise ValueError("foreign prediction request or task")
        targets = absolute_h64(reply, q)
        self._check_style(reply)
        return Block(ctx, tuple(t[:7] for t in targets), tuple(t[7] for t in targets),
                     self.z_id, *self.style)

    def _check_style(self, reply):
        identity = style_identity(reply)
        if self.style is not None and identity != self.style:
            raise ValueError("style z changed within task")
        self.style = identity
        self.z_id = style_id(identity[0])

    def close(self):
        self.worker.shutdown(wait=False)
