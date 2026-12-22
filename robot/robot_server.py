"""Panda2018 robot service. Physical motion is disabled unless explicitly enabled."""

import argparse
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import subprocess
import threading
import time
import uuid

from common import ROOT, config, joints


MODES = ("mock", "read-only", "dry-run", "hardware")


class SafetyError(ValueError):
    pass


def validate_limits(q, action, duration, cfg, *, hardware=False):
    q = joints(q)
    action = joints(action)
    low_key = "hardware_min" if hardware else "sim_min"
    high_key = "hardware_max" if hardware else "sim_max"
    low, high = joints(cfg[low_key]), joints(cfg[high_key])
    minimum = float(cfg["trajectory_duration_min_s"])
    maximum = float(cfg["trajectory_duration_max_s"])
    if not math.isfinite(duration) or not minimum <= duration <= maximum:
        raise SafetyError(f"trajectory duration must be between {minimum} and {maximum} s")
    cap = float(cfg["max_delta_rad"])
    if not 0 < cap <= float(cfg["max_safe_delta_rad"]):
        raise SafetyError("invalid configured delta cap")
    target = []
    for index, (start, delta, lo, hi) in enumerate(zip(q, action, low, high), 1):
        if not lo < hi or not lo <= start <= hi:
            raise SafetyError(f"joint {index} state is outside configured limits")
        if abs(delta) > cap:
            raise SafetyError(f"joint {index} action exceeds {cap} rad")
        if not lo <= start + delta <= hi:
            raise SafetyError(f"joint {index} target is outside configured limits")
        target.append(start + delta)
    return target


class ControllerBridge:
    """Line protocol bridge to the existing C++ controller."""

    def __init__(self, executable, robot_ip, cfg):
        command = [str(executable), "hardware", robot_ip,
                   str(cfg["trajectory_duration_s"]), str(cfg["max_delta_rad"])]
        command.extend(map(str, cfg["hardware_min"] + cfg["hardware_max"]))
        self.process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True,
        )

    def _request(self, command):
        exit_code = self.process.poll()
        if exit_code is not None:
            error = self.process.stderr.read().strip() or "no stderr output"
            raise RuntimeError(
                f"controller exited with code {exit_code}: {error}"
            )
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline().strip()
        if not line:
            exit_code = self.process.wait(timeout=1)
            error = self.process.stderr.read().strip() or "no stderr output"
            raise RuntimeError(
                f"controller closed unexpectedly (exit code {exit_code}): {error}"
            )
        return line

    def state(self):
        return joints(list(map(float, self._request("state").split())))

    def move(self, action, _duration):
        line = self._request("move " + " ".join(map(str, action)))
        if line != "done":
            raise RuntimeError(f"controller rejected action: {line}")

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()


class RobotBackend:
    def __init__(self, mode, cfg, *, executable=None, robot_ip=None, enable_motion=False):
        if mode not in MODES:
            raise ValueError(f"unsupported mode {mode!r}")
        if mode == "hardware" and not enable_motion:
            raise ValueError("hardware mode requires --enable-motion")
        if mode == "read-only" and not executable:
            raise ValueError("read-only mode requires --controller")
        self.mode = mode
        self.cfg = cfg
        self.enable_motion = enable_motion
        self.q = list(cfg.get("initial_q", [0.0, 0.0, 0.0, -1.5, 0.0, 1.5, 0.0]))
        joints(self.q)
        self.lock = threading.Lock()
        self.controller = None
        if mode in ("read-only", "hardware"):
            self.controller = ControllerBridge(Path(executable), robot_ip, cfg)
            self.q = self.controller.state()
        self.started_at = time.time()
        self.actions_executed = 0
        self.last_action_at = None
        self._state_sequence = 0
        self._state_snapshots = OrderedDict()
        self._validated_commands = OrderedDict()
        self._consumed_commands = OrderedDict()

    def close(self):
        if self.controller:
            self.controller.close()

    def _remember_state(self, q):
        self._state_sequence += 1
        state_id = str(self._state_sequence)
        snapshot = {
            "q": list(q),
            "mode": self.mode,
            "motion_enabled": self.mode == "hardware" and self.enable_motion,
            "timestamp": time.time(),
            "state_id": state_id,
            "created_mono": time.monotonic(),
        }
        self._state_snapshots[state_id] = snapshot
        while len(self._state_snapshots) > 64:
            self._state_snapshots.popitem(last=False)
        return {key: value for key, value in snapshot.items() if key != "created_mono"}

    def _snapshot(self, state_id, expected_q):
        snapshot = self._state_snapshots.get(str(state_id))
        if snapshot is None:
            raise SafetyError("unknown or expired robot state snapshot")
        if expected_q is not None:
            expected = joints(expected_q)
            tolerance = float(self.cfg["expected_state_tolerance_rad"])
            if any(abs(a - b) > tolerance for a, b in zip(snapshot["q"], expected)):
                raise SafetyError("expected_q disagrees with the selected state snapshot")
        age = time.monotonic() - float(snapshot["created_mono"])
        if age < 0 or age > float(self.cfg["max_age_s"]):
            raise SafetyError("robot state snapshot is stale")
        if snapshot["mode"] != self.mode or snapshot["motion_enabled"] != (
            self.mode == "hardware" and self.enable_motion
        ):
            raise SafetyError("robot mode or motion permission changed")
        return snapshot

    def state(self):
        with self.lock:
            if self.controller:
                self.q = self.controller.state()
            return self._remember_state(self.q)

    def status(self):
        with self.lock:
            controller_status = "not-running"
            if self.controller:
                controller_status = "running" if self.controller.process.poll() is None else "failed"
            return {
                "mode": self.mode,
                "motion_enabled": self.mode == "hardware" and self.enable_motion,
                "controller_status": controller_status,
                "actions_executed": self.actions_executed,
                "last_action_at": self.last_action_at,
                "uptime_s": time.time() - self.started_at,
            }

    def validate(self, action, duration, expected_q=None, state_id=None):
        with self.lock:
            hardware = self.mode in ("read-only", "hardware")
            if hardware and duration != float(self.cfg["trajectory_duration_s"]):
                raise SafetyError("hardware controller duration is fixed at trajectory_duration_s")
            if state_id is None:
                if expected_q is None:
                    raise SafetyError("validation requires expected_q and state_id")
                raise SafetyError("validation requires a robot state_id")
            if expected_q is None:
                raise SafetyError("validation requires expected_q")
            snapshot = self._snapshot(state_id, expected_q)
            target = validate_limits(snapshot["q"], action, duration,
                                     self.cfg, hardware=hardware)
            command_id = uuid.uuid4().hex
            self._validated_commands[command_id] = {
                "action": list(action), "duration": duration,
                "state_id": snapshot["state_id"], "state_q": list(snapshot["q"]),
                "target_q": list(target), "issued_mono": time.monotonic(),
            }
            while len(self._validated_commands) > 256:
                self._validated_commands.popitem(last=False)
            return {"valid": True, "target_q": target, "duration_s": duration,
                    "state_id": snapshot["state_id"], "state_q": list(snapshot["q"]),
                    "state_timestamp": snapshot["timestamp"],
                    "command_id": command_id}

    def execute(self, action, duration, expected_q=None, state_id=None, command_id=None):
        with self.lock:
            if not command_id or not state_id:
                raise SafetyError("action requires both command_id and state_id")
            if expected_q is None:
                raise SafetyError("action requires expected_q")
            if command_id in self._consumed_commands:
                raise SafetyError("duplicate robot command rejected")
            command = self._validated_commands.get(command_id)
            if command is None:
                raise SafetyError("unknown or expired robot command_id")
            if time.monotonic() - command["issued_mono"] > float(self.cfg["max_age_s"]):
                self._validated_commands.pop(command_id, None)
                raise SafetyError("validated robot command is stale")
            if command["state_id"] != str(state_id):
                raise SafetyError("command_id does not match state_id")
            if command["action"] != list(action) or command["duration"] != duration:
                raise SafetyError("command differs from validated action")
            snapshot = self._snapshot(state_id, expected_q)
            if snapshot["q"] != command["state_q"]:
                raise SafetyError("validated state snapshot changed")
            self._validated_commands.pop(command_id)
            self._consumed_commands[command_id] = time.monotonic()
            while len(self._consumed_commands) > 512:
                self._consumed_commands.popitem(last=False)
            hardware = self.mode in ("read-only", "hardware")
            if hardware and duration != float(self.cfg["trajectory_duration_s"]):
                raise SafetyError("hardware controller duration is fixed at trajectory_duration_s")
            if self.controller:
                self.q = self.controller.state()
            if expected_q is not None:
                if any(abs(a - b) > float(self.cfg["expected_state_tolerance_rad"])
                       for a, b in zip(self.q, joints(expected_q))):
                    raise SafetyError("robot state changed since the observation")
            target = validate_limits(self.q, action, duration, self.cfg, hardware=hardware)
            if command_id is not None and any(
                abs(a - b) > float(self.cfg["expected_state_tolerance_rad"])
                for a, b in zip(target, command["target_q"])
            ):
                raise SafetyError("current target differs from validated target")
            if self.mode in ("read-only", "dry-run"):
                return {"executed": False, "valid": True, "q": list(self.q),
                        "target_q": target, "mode": self.mode}
            if self.mode == "hardware":
                self.controller.move(action, duration)
                self.q = self.controller.state()
            else:
                self.q = target
            self.actions_executed += 1
            self.last_action_at = time.monotonic()
            return {"executed": True, "valid": True, "q": list(self.q),
                    "target_q": target, "mode": self.mode}


class Handler(BaseHTTPRequestHandler):
    def _json(self, status, payload):
        data = json.dumps(payload, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _body(self):
        size = int(self.headers.get("Content-Length", 0))
        if not 0 < size <= 4096:
            raise ValueError("request body must contain at most 4096 bytes")
        return json.loads(self.rfile.read(size))

    def _action(self, body):
        action = body.get("action", body.get("delta"))
        duration = float(body.get("duration_s", body.get("duration")))
        return joints(action), duration

    def do_GET(self):
        try:
            if self.path == "/state":
                return self._json(200, self.server.backend.state())
            if self.path in ("/status", "/health"):
                return self._json(200, self.server.backend.status())
            self._json(404, {"error": "unknown endpoint"})
        except Exception as exc:
            self._json(503, {"error": f"robot controller unavailable: {exc}"})

    def do_POST(self):
        try:
            body = self._body()
            if self.path == "/validate":
                action, duration = self._action(body)
                return self._json(200, self.server.backend.validate(
                    action, duration, body.get("expected_q"), body.get("state_id")))
            if self.path in ("/action", "/move"):
                action, duration = self._action(body)
                return self._json(200, self.server.backend.execute(
                    action, duration, body.get("expected_q"),
                    body.get("state_id"), body.get("command_id")))
            self._json(404, {"error": "unknown endpoint"})
        except SafetyError as exc:
            self._json(422, {"error": str(exc)})
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            self._json(400, {"error": str(exc)})
        except Exception as exc:
            self._json(500, {"error": str(exc)})

    def log_message(self, fmt, *args):
        print(f"robot {self.address_string()} - {fmt % args}", flush=True)


def create_server(host, port, backend):
    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    server.backend = backend
    return server


def main():
    parser = argparse.ArgumentParser(description="Panda2018 ManiWays robot server")
    parser.add_argument("--mode", choices=MODES, default="mock")
    parser.add_argument("--bind")
    parser.add_argument("--port", type=int)
    parser.add_argument("--controller", type=Path,
                        default=ROOT / "build" / "franka_controller")
    parser.add_argument("--enable-motion", action="store_true")
    args = parser.parse_args()
    net, cfg = config("network"), config("robot")
    if args.mode in ("read-only", "hardware") and not args.controller.exists():
        parser.error("controller executable not found; build robot/franka_controller")
    if args.mode in ("read-only", "hardware") and (
        cfg["hardware_min"] is None or cfg["hardware_max"] is None
    ):
        parser.error("hardware_min and hardware_max must be configured for hardware access")
    backend = RobotBackend(
        args.mode, cfg,
        executable=args.controller if args.mode in ("read-only", "hardware") else None,
        robot_ip=net["robot_ip"], enable_motion=args.enable_motion,
    )
    try:
        with create_server(args.bind or net["robot_server_bind"],
                           args.port or net["robot_server_port"], backend) as server:
            print(f"robot server mode={args.mode} on port={server.server_port}", flush=True)
            server.serve_forever()
    finally:
        backend.close()


if __name__ == "__main__":
    main()
