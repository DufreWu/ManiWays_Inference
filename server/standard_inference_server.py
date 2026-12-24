"""Standalone HTTP benchmark server for the standard RDT-1B checkpoint."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import traceback

from common import config
from .preprocessing import preprocess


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
        data = json.dumps({
            "model_mode": self.server.model.mode,
            "instruction": self.server.model.expected_instruction,
            "horizon": self.server.model.horizon,
            "action_interval_s": self.server.model.action_step_s,
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        if self.path != "/infer":
            return self._json_error(404, "unknown endpoint")
        try:
            self.connection.settimeout(5)
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 16 * 1024**2:
                return self._json_error(413, "request too large")
            observation = json.loads(self.rfile.read(size))
            inputs = preprocess(observation)
            request_id = observation["id"]
            if not isinstance(request_id, str) or not request_id:
                raise ValueError("invalid request id")
        except Exception as exc:
            return self._json_error(400, f"invalid observation: {exc}")

        try:
            model = self.server.model
            begin_task = getattr(model, "begin_task", None)
            if callable(begin_task):
                begin_task(observation.get("task_id"))
            actions = model.predict(*inputs)
            data = json.dumps(
                {
                    "id": request_id,
                    "task_id": observation.get("task_id"),
                    "type": "joint_delta_rad_plus_gripper",
                    "actions": actions,
                    "action_semantics": model.action_semantics,
                    "joint_order": ["J1", "J2", "J3", "J4", "J5", "J6", "J7"],
                    "units": ["rad"] * 7 + ["normalized"],
                    "gripper": {
                        "output_index": 7,
                        "command_semantics": "-1 close, +1 open",
                        "state_field": "gripper_position_m",
                    },
                    "horizon": model.horizon,
                    "action_interval_s": model.action_step_s,
                    "model_mode": model.mode,
                },
                allow_nan=False,
            ).encode()
        except Exception as exc:
            traceback.print_exc()
            return self._json_error(500, f"model inference failed: {exc}")

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main():
    parser = argparse.ArgumentParser(description="Standard RDT-1B HTTP benchmark")
    parser.add_argument("--host", default=config("network")["bind"])
    cfg = config("model_standard_rdt")
    parser.add_argument("--port", type=int, default=cfg["inference"]["port"])
    parser.add_argument("--device", default=cfg["inference"]["device"])
    parser.add_argument("--checkpoint", default=cfg["checkpoint_path"])
    args = parser.parse_args()
    from .standard_rdt_model import StandardRDTModel
    cfg["inference"]["device"] = args.device
    cfg["checkpoint_path"] = args.checkpoint
    model = StandardRDTModel(cfg)
    with HTTPServer((args.host, args.port), Handler) as server:
        server.model = model
        print(f"standard-rdt-1b ready on {args.host}:{args.port} device={model.device}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
