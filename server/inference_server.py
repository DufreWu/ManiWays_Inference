from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import traceback

from common import config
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

    def do_POST(self):
        if self.path != "/infer":
            return self._json_error(404, "unknown endpoint")
        try:
            self.connection.settimeout(5)
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 16 * 1024**2:
                return self._json_error(413, "request too large")
            obs = json.loads(self.rfile.read(size))
            inputs = preprocess(obs)
            request_id = obs["id"]
            if not isinstance(request_id, str) or not request_id:
                raise ValueError("invalid request id")
        except Exception as exc:
            return self._json_error(400, f"invalid observation: {exc}")
        try:
            actions = self.server.model.predict(*inputs)
            response = {
                "id": request_id,
                "type": "joint_delta_rad",
                "actions": actions,
                "action_semantics": self.server.model.action_semantics,
                "joint_order": ["J1", "J2", "J3", "J4", "J5", "J6", "J7"],
                "units": "rad",
                "horizon": self.server.model.horizon,
                "action_interval_s": self.server.model.action_step_s,
                "model_mode": self.server.model.mode,
            }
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
    model = create_model()
    net = config("network")
    with HTTPServer((net["bind"], net["port"]), Handler) as server:
        server.model = model
        server.serve_forever()
