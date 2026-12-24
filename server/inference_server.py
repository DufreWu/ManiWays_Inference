from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import traceback

from common import config
from realtime import ABSOLUTE_H64, Context, VERSION, CAMERAS, unpack
from .preprocessing import preprocess
from .vla_model import create_model


class Handler(BaseHTTPRequestHandler):
    def _json_error(self, status, error):
        body = json.dumps({"error": error}).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/status":
            return self._json_error(404, "unknown endpoint")
        model = self.server.model
        data = json.dumps({
            "model_mode": model.mode,
            "seed_probe": getattr(self.server, "seed_probe", False),
            "instruction": getattr(model, "expected_instruction", None),
            "horizon": model.horizon,
            "action_interval_s": model.action_step_s,
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        probe = getattr(self.server, "seed_probe", False)
        if self.path != ("/probe" if probe else "/infer"):
            return self._json_error(404, "unknown endpoint")
        try:
            self.connection.settimeout(5)
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 16 * 1024**2:
                return self._json_error(413, "request too large")
            obs = json.loads(self.rfile.read(size))
            context = None
            if "protocol" in obs:
                context = unpack(obs["context"])
                if (obs["protocol"] != VERSION or not isinstance(context, Context)
                        or tuple(obs["camera_order"]) != CAMERAS
                        or (context.task_id, context.request_id, context.state_id) !=
                           (obs["task_id"], obs["id"], obs["robot_state_id"])):
                    raise ValueError("invalid realtime request")
            if probe != ("probe_pair" in obs) or (probe and (
                    context is None or not isinstance(obs["probe_pair"], list))):
                raise ValueError("wrong seed probe mode")
            absolute = "requested_action_semantics" in obs
            if absolute and (not context or self.server.model.mode != "pickcube"
                             or obs["requested_action_semantics"] != ABSOLUTE_H64):
                raise ValueError("unsupported realtime action semantics")
            inputs = preprocess(obs)
            if context and any(im.shape != (384, 384, 3) for group in inputs[4] if group
                               for im in group.values()):
                raise ValueError("expected native 384x384 views")
            request_id = obs["id"]
            if not isinstance(request_id, str) or not request_id:
                raise ValueError("invalid request id")
        except Exception as exc:
            return self._json_error(400, f"invalid observation: {exc}")
        try:
            begin_task = getattr(self.server.model, "begin_task", None)
            if context:
                model = self.server.model
                first = inputs[4][0] is None
                if first == (model.current_task_id == context.task_id):
                    raise ValueError("model task changed or first history replayed")
            if probe:
                begin_task(obs["task_id"], probe_pair=tuple(obs["probe_pair"]))
            elif callable(begin_task):
                begin_task(obs.get("task_id"))
            if absolute:
                actions = self.server.model.predict(*inputs, absolute_h64=True)
                semantics = ABSOLUTE_H64
            else:
                actions = self.server.model.predict(*inputs)
                semantics = self.server.model.action_semantics
            if semantics == "joint_delta_rad":
                action_type = "joint_delta_rad"
                units = "rad"
                gripper = None
            elif semantics in ("joint_delta_rad_plus_gripper", ABSOLUTE_H64):
                action_type = semantics
                units = ["rad"] * 7 + ["normalized"]
                gripper = {
                    "output_index": 7,
                    "command_semantics": "-1 close, 0 hold, +1 open",
                    "state_field": "gripper_position_m",
                }
            else:
                raise ValueError(f"unsupported model action semantics: {semantics!r}")
            response = {
                "id": request_id,
                "task_id": obs.get("task_id"),
                "type": action_type,
                "actions": actions,
                "action_semantics": semantics,
                "joint_order": ["J1", "J2", "J3", "J4", "J5", "J6", "J7"],
                "units": units,
                "horizon": self.server.model.horizon,
                "action_interval_s": self.server.model.action_step_s,
                "model_mode": self.server.model.mode,
            }
            style_z = getattr(self.server.model, "task_style_z", None)
            if style_z is not None:
                response["style_z"] = style_z
            if context:
                model = self.server.model
                info = getattr(model.policy, "style_state", None) or {}
                source = info.get("source")
                if source == "fixed" and model.reference_id:
                    source = model.style_source
                seed = (info.get("prior_sampling") or {}).get("seed")
                response.update(protocol=VERSION, context=obs["context"], camera_order=CAMERAS,
                                style=dict(source=source, seed=seed,
                                           reference_id=getattr(model, "reference_id", None)))
            if probe:
                response["probe_pair"] = model.probe_pair
                response["prediction_state"] = model.policy.prediction_state
            if gripper is not None:
                response["gripper"] = gripper
            data = json.dumps(response, allow_nan=False).encode()
        except Exception as exc:
            traceback.print_exc()
            return self._json_error(500, f"model inference failed: {exc}")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    # Model loading is intentionally outside the request path. A failed RDT
    # initialization terminates startup instead of serving zero actions.
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-probe", action="store_true", help="isolated A033 replay on 8002, no /infer")
    args = parser.parse_args()
    model = create_model()
    if args.seed_probe and model.mode != "pickcube":
        parser.error("seed probe requires PickCube")
    net = config("network")
    with HTTPServer((net["bind"], 8002 if args.seed_probe else net["port"]), Handler) as server:
        server.seed_probe = args.seed_probe
        server.model = model
        server.serve_forever()
