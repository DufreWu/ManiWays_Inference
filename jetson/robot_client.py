"""HTTP/JSON client for the Panda2018 robot service."""

import json
import http.client
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener


class RobotClientError(RuntimeError):
    pass


class RobotClient:
    def __init__(self, host, port, timeout_s=2.0):
        self.base_url = f"http://{host}:{int(port)}"
        self.timeout_s = float(timeout_s)
        self.http = build_opener(ProxyHandler({}))

    def _request(self, method, path, payload=None):
        data = None if payload is None else json.dumps(payload, allow_nan=False).encode()
        request = Request(
            self.base_url + path, data=data, method=method,
            headers={"Content-Type": "application/json"} if data else {},
        )
        try:
            with self.http.open(request, timeout=self.timeout_s) as response:
                return json.loads(response.read(65536))
        except HTTPError as exc:
            detail = exc.read(65536).decode(errors="replace")
            raise RobotClientError(f"robot server {path} failed ({exc.code}): {detail}") from exc
        except (URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RobotClientError(f"robot server {path} failed: {exc}") from exc
        except (http.client.RemoteDisconnected, ConnectionError, OSError) as exc:
            raise RobotClientError(f"robot server {path} connection lost: {exc}") from exc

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
