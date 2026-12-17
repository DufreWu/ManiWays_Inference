from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import traceback

from common import config
from .preprocessing import preprocess
from .vla_model import VLAModel


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/infer":
            return self.send_error(404)
        try:
            self.connection.settimeout(5)
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 12 * 1024**2:
                return self.send_error(413)
            obs = json.loads(self.rfile.read(size))
            inputs = preprocess(obs)
            request_id = obs["id"]
        except Exception:
            return self.send_error(400)
        try:
            data = json.dumps(dict(id=request_id, type="joint_delta_rad",
                                   actions=self.server.model.predict(*inputs)),
                              allow_nan=False).encode()
        except Exception:
            traceback.print_exc()
            return self.send_error(500)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    net = config("network")
    with HTTPServer((net["bind"], net["port"]), Handler) as server:
        server.model = VLAModel()
        server.serve_forever()
