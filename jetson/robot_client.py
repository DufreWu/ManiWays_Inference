"""HTTP/JSON client for the Panda2018 robot service."""

import json
import http.client
import math
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener


class RobotClientError(RuntimeError):
    pass


class InvalidGripperPrediction(RobotClientError):
    """Local validation failure before any HTTP request."""


class RobotClient:
    def __init__(self, host, port, timeout_s=2.0):
        self.base_url = f"http://{host}:{int(port)}"
        self.timeout_s = float(timeout_s)
        self.http = build_opener(ProxyHandler({}))

    def _request(self, method, path, payload=None, *, timeout=None):
        data = None if payload is None else json.dumps(payload, allow_nan=False).encode()
        request = Request(
            self.base_url + path, data=data, method=method,
            headers={"Content-Type": "application/json"} if data else {},
        )
        try:
            with self.http.open(request, timeout=self.timeout_s if timeout is None else timeout) as response:
                return json.loads(response.read(1024*1024 if path.startswith("/realtime/") else 65536))
        except HTTPError as exc:
            detail = exc.read(65536).decode(errors="replace")
            raise RobotClientError(f"robot server {path} failed ({exc.code}): {detail}") from exc
        except (URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RobotClientError(f"robot server {path} failed: {exc}") from exc
        except (http.client.RemoteDisconnected, ConnectionError, OSError) as exc:
            raise RobotClientError(f"robot server {path} connection lost: {exc}") from exc

    def _chunk_request(self, method, path, payload):
        from common import config
        model_timeout = float(config("robot").get("model_chunk_max_duration_s", 120.0)) + 15.0
        # The state polling thread shares this client. Never change its deadline.
        return self._request(method, path, payload, timeout=max(self.timeout_s, model_timeout))

    def state(self):
        result = self._request("GET", "/state")
        return result

    def status(self):
        return self._request("GET", "/status")

    def validate(self, action, duration_s, expected_q=None, state_id=None):
        payload = {"action": list(action), "duration_s": float(duration_s)}
        if expected_q is not None:
            payload["expected_q"] = list(expected_q)
        if state_id is not None:
            payload["state_id"] = state_id
        return self._request("POST", "/validate", payload)

    def execute(self, action, duration_s, expected_q=None, state_id=None, command_id=None):
        if expected_q is None or state_id is None or command_id is None:
            raise RobotClientError(
                "execute requires expected_q, state_id and command_id"
            )
        payload = {"action": list(action), "duration_s": float(duration_s)}
        payload["expected_q"] = list(expected_q)
        payload["state_id"] = state_id
        payload["command_id"] = command_id
        return self._request("POST", "/action", payload)

    def validate_chunk(self, actions, action_interval_s, expected_q, state_id):
        payload = {
            "actions": [list(action) for action in actions],
            "action_interval_s": float(action_interval_s),
            "expected_q": list(expected_q),
            "state_id": state_id,
        }
        # Report the raw prediction before JSON encoding or remote validation
        # loses the location of an invalid command. Never modify the trajectory.
        commands = [(i, row[7]) for i, row in enumerate(payload["actions"], 1)
                    if len(row) == 8]
        finite = [v for _, v in commands if type(v) in (int, float) and math.isfinite(v)]
        invalid = [(i, v) for i, v in commands
                   if type(v) not in (int, float) or not -1 <= v <= 1]
        if invalid:
            step, value = invalid[0]
            bounds = f"[{min(finite)}, {max(finite)}]" if finite else "none"
            raise InvalidGripperPrediction(
                f"Invalid gripper prediction at step {step}/{len(payload['actions'])}: "
                f"{value!r} (expected finite value in [-1, 1]); "
                f"invalid steps={len(invalid)}, finite range={bounds}"
            )
        return self._chunk_request("POST", "/trajectory/validate", payload)

    def execute_chunk(self, actions, action_interval_s, expected_q, state_id, command_id):
        payload = {
            "actions": [list(action) for action in actions],
            "action_interval_s": float(action_interval_s),
            "expected_q": list(expected_q),
            "state_id": state_id,
            "command_id": command_id,
        }
        return self._chunk_request("POST", "/trajectory/action", payload)

    def queue_chunk(self, actions, action_interval_s, expected_q, window_id=None, task_id=None):
        payload = {
            "actions": [list(action) for action in actions],
            "action_interval_s": float(action_interval_s),
            "expected_q": list(expected_q),
        }
        if task_id is not None:
            payload["task_id"] = task_id
        if window_id is not None:
            payload["window_id"] = str(window_id)
        return self._request("POST", "/trajectory/queue", payload)

    def next_queued_segment(self):
        return self._request("POST", "/trajectory/queue-next", {})

    def closed_loop_status(self):
        return self._request("GET", "/trajectory/closed-loop-status")

    def stop_loop(self):
        return self._request("POST", "/trajectory/stop", {})

    def heartbeat(self, task_id):
        return self._request("POST", "/trajectory/heartbeat", {"task_id": task_id})

    def clock_mapping(self, version=1, attempts=5):
        import time
        from realtime import Mapping
        samples = []
        for _ in range(attempts):
            sent = time.monotonic_ns()
            remote = self._request("GET", "/clock")["panda_ns"]
            samples.append(Mapping.from_ping(sent, remote, time.monotonic_ns(), version))
        best = min(samples, key=lambda x: x.error_ns)
        if best.error_ns > 5_000_000:
            raise TimeoutError("Panda clock uncertainty exceeds 5 ms")
        return best


class RealtimeClient:
    """Task-scoped Panda control. Calls use separate HTTP connections."""
    def __init__(self, robot, task_id):
        self.robot, self.task_id = robot, task_id

    def __getattr__(self, name):
        from realtime import CONTROL_OPS, VERSION, unpack, wire
        if name not in CONTROL_OPS:
            raise AttributeError(name)

        def call(*args):
            data = self.robot._request("POST", "/realtime/"+name,
                                       dict(protocol=VERSION,task_id=self.task_id,args=wire(args)))
            if data["task_id"] != self.task_id or data["protocol"] != VERSION:
                raise ValueError("foreign controller reply")
            return data["result"] if name=="read" else unpack(data["result"])
        return call

    def state(self):
        return self.read()

    def heartbeat(self):
        return self.robot.heartbeat(self.task_id)
