"""Panda2018 robot service. Physical motion is disabled unless explicitly enabled."""

import argparse
from collections import OrderedDict
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import subprocess
import threading
import time
import uuid

from common import ROOT, config, joints
from .trajectory_planner import absolute_targets, plan_chunk, validate_trajectory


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

    def __init__(self, executable, robot_ip, cfg, *, mode="hardware"):
        command = [str(executable), mode, robot_ip,
                   str(cfg["trajectory_duration_s"]), str(cfg["max_delta_rad"])]
        low_key = "hardware_min" if mode == "hardware" else "sim_min"
        high_key = "hardware_max" if mode == "hardware" else "sim_max"
        command.extend(map(str, cfg[low_key] + cfg[high_key]))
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

    def trajectory(self, plan):
        targets = plan["chunk_targets"]
        durations = plan["chunk_durations"]
        velocities = plan["chunk_velocities"]
        accelerations = plan["chunk_accelerations"]
        values = [str(len(targets))]
        for index, target in enumerate(targets):
            segment = [durations[index], *target,
                       *velocities[index], *velocities[index + 1],
                       *accelerations[index], *accelerations[index + 1]]
            values.extend(map(str, segment))
        line = self._request("trajectory " + " ".join(values))
        if line != "done":
            raise RuntimeError(f"controller rejected trajectory: {line}")

    def queue_trajectory(self, plan, start_q):
        targets = plan["chunk_targets"]
        durations = plan["chunk_durations"]
        velocities = plan["chunk_velocities"]
        accelerations = plan["chunk_accelerations"]
        values = [*joints(start_q), str(len(targets))]
        for index, target in enumerate(targets):
            segment = [durations[index], *target,
                       *velocities[index], *velocities[index + 1],
                       *accelerations[index], *accelerations[index + 1]]
            values.extend(segment)
        line = self._request("queue " + " ".join(map(str, values)))
        if not line.startswith("queued "):
            raise RuntimeError(f"controller rejected queued trajectory: {line}")
        return int(line.split()[1])

    def next_queued_segment(self):
        line = self._request("queue-next")
        if line != "done":
            raise RuntimeError(f"controller rejected queued segment: {line}")

    def closed_loop_status(self):
        line = self._request("closed-loop-status")
        if line.startswith("error "):
            raise RuntimeError(f"closed-loop controller failed: {line[6:]}")
        if line.startswith("active "):
            return {"state": "active", "depth": int(line.split()[1])}
        if line in ("completed", "idle"):
            return {"state": line, "depth": 0}
        raise RuntimeError(f"controller returned invalid closed-loop status: {line}")

    def clear_trajectory_queue(self):
        line = self._request("queue-clear")
        if line != "cleared":
            raise RuntimeError(f"controller rejected queue clear: {line}")

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()


class RobotBackend:
    def __init__(self, mode, cfg, *, executable=None, robot_ip=None, enable_motion=False):
        enable_trajectory = bool(cfg.get("_enable_trajectory", False))
        enable_model_chunk = bool(cfg.get("_enable_model_chunk", False))
        enable_hardware_closed_loop = bool(cfg.get("_enable_hardware_closed_loop", False))
        if mode not in MODES:
            raise ValueError(f"unsupported mode {mode!r}")
        if mode == "hardware" and not enable_motion:
            raise ValueError("hardware mode requires --enable-motion")
        if mode == "read-only" and not executable:
            raise ValueError("read-only mode requires --controller")
        self.mode = mode
        self.cfg = cfg
        self.enable_motion = enable_motion
        self.enable_trajectory = enable_trajectory
        self.enable_model_chunk = enable_model_chunk
        self.enable_hardware_closed_loop = enable_hardware_closed_loop
        self.q = list(cfg.get("initial_q", [0.0, 0.0, 0.0, -1.5, 0.0, 1.5, 0.0]))
        joints(self.q)
        self.lock = threading.Lock()
        self.controller = None
        if mode in ("read-only", "hardware"):
            self.controller = ControllerBridge(Path(executable), robot_ip, cfg)
            self.q = self.controller.state()
        elif mode == "mock" and executable:
            self.controller = ControllerBridge(Path(executable), robot_ip, cfg, mode="sim")
            self.q = self.controller.state()
        self.started_at = time.time()
        self.actions_executed = 0
        self.last_action_at = None
        self._state_sequence = 0
        self._state_snapshots = OrderedDict()
        self._validated_commands = OrderedDict()
        self._consumed_commands = OrderedDict()
        self._simulator_queue_endpoint = list(self.q)
        self._simulator_queue_segments = 0
        self._simulator_queue_durations = deque()
        self._simulator_queue_consume_active = False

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
                # Command age is checked after validation completes. Full chunks
                # can spend longer planning, so issue time is recorded at the end
                # of validate_chunk; hardware state is re-read below.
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

    def validate_chunk(self, actions, interval_s, expected_q=None, state_id=None):
        with self.lock:
            if state_id is None or expected_q is None:
                raise SafetyError("trajectory validation requires expected_q and state_id")
            if not isinstance(actions, list) or not 1 <= len(actions) <= 64:
                raise SafetyError("trajectory chunk must contain 1 to 64 actions")
            snapshot = self._snapshot(state_id, expected_q)
            if not math.isclose(float(interval_s), float(self.cfg["model_action_interval_s"]),
                                rel_tol=0.01, abs_tol=1e-6):
                raise SafetyError("trajectory interval disagrees with model configuration")
            checked = [joints(action) for action in actions]
            targets = absolute_targets(snapshot["q"], checked)
            hardware = self.mode in ("read-only", "hardware")
            low = self.cfg["hardware_min" if hardware else "sim_min"]
            high = self.cfg["hardware_max" if hardware else "sim_max"]
            planned = plan_chunk(
                snapshot["q"], targets,
                interval_s=float(interval_s),
                velocity_limit_rad_s=float(self.cfg["max_velocity_rad_s"]),
                acceleration_limit_rad_s2=float(self.cfg["max_acceleration_rad_s2"]),
                low=low, high=high,
            )
            validate_trajectory(
                planned,
                velocity_limit_rad_s=float(self.cfg["max_velocity_rad_s"]),
                acceleration_limit_rad_s2=float(self.cfg["max_acceleration_rad_s2"]),
            )
            command_id = uuid.uuid4().hex
            self._validated_commands[command_id] = {
                "chunk_actions": checked,
                "chunk_interval": float(interval_s),
                "chunk_targets": planned.targets.tolist(),
                "chunk_durations": planned.segment_duration_s.tolist(),
                "chunk_velocities": planned.knot_velocity.tolist(),
                "chunk_accelerations": planned.knot_acceleration.tolist(),
                "chunk_duration": planned.duration_s,
                "state_id": snapshot["state_id"],
                "state_q": list(snapshot["q"]),
                "issued_mono": time.monotonic(),
            }
            while len(self._validated_commands) > 256:
                self._validated_commands.popitem(last=False)
            return {
                "valid": True,
                "target_q": planned.targets[-1].tolist(),
                "targets_q": planned.targets.tolist(),
                "segment_duration_s": planned.segment_duration_s.tolist(),
                "duration_s": planned.duration_s,
                "state_id": snapshot["state_id"],
                "state_q": list(snapshot["q"]),
                "state_timestamp": snapshot["timestamp"],
                "command_id": command_id,
            }

    def execute_chunk(self, actions, interval_s, expected_q=None, state_id=None, command_id=None):
        with self.lock:
            if not command_id or not state_id or expected_q is None:
                raise SafetyError("trajectory action requires command_id, state_id and expected_q")
            if command_id in self._consumed_commands:
                raise SafetyError("duplicate robot command rejected")
            command = self._validated_commands.get(command_id)
            if command is None:
                raise SafetyError("unknown or expired robot command_id")
            if time.monotonic() - command["issued_mono"] > float(self.cfg["max_age_s"]):
                self._validated_commands.pop(command_id, None)
                raise SafetyError("validated robot command is stale")
            checked = [joints(action) for action in actions]
            if (command.get("chunk_actions") != checked
                    or command.get("chunk_interval") != float(interval_s)
                    or command["state_id"] != str(state_id)):
                raise SafetyError("trajectory differs from validated command")
            snapshot = self._state_snapshots.get(str(state_id))
            if snapshot is None:
                raise SafetyError("unknown or expired robot state snapshot")
            expected = joints(expected_q)
            if snapshot["mode"] != self.mode or snapshot["motion_enabled"] != (
                self.mode == "hardware" and self.enable_motion
            ):
                raise SafetyError("robot mode or motion permission changed")
            if any(abs(a - b) > float(self.cfg["expected_state_tolerance_rad"])
                   for a, b in zip(snapshot["q"], expected)):
                raise SafetyError("expected_q disagrees with selected state snapshot")
            if self.mode in ("read-only", "dry-run"):
                result = {
                    "executed": False, "valid": True, "q": list(snapshot["q"]),
                    "target_q": command["chunk_targets"][-1],
                    "duration_s": command["chunk_duration"], "mode": self.mode,
                }
            elif self.mode == "mock":
                if self.controller:
                    self.controller.trajectory(command)
                    self.q = self.controller.state()
                    if any(abs(a - b) > float(self.cfg["expected_state_tolerance_rad"])
                           for a, b in zip(self.q, command["chunk_targets"][-1])):
                        raise SafetyError("simulator trajectory end state differs from validated target")
                else:
                    self.q = list(command["chunk_targets"][-1])
                result = {
                    "executed": True, "valid": True, "q": list(self.q),
                    "target_q": list(self.q), "duration_s": command["chunk_duration"],
                    "mode": self.mode,
                }
            else:
                action_count = len(command["chunk_actions"])
                is_model_chunk = action_count > 1
                if is_model_chunk and not self.enable_model_chunk:
                    raise SafetyError("hardware model chunk execution is not enabled")
                if not is_model_chunk and not self.enable_trajectory:
                    raise SafetyError("hardware chunk execution is not enabled")
                if is_model_chunk and action_count > 64:
                    raise SafetyError("hardware model chunk exceeds 64 segments")
                if not is_model_chunk and action_count > int(self.cfg["hardware_trajectory_max_segments"]):
                    raise SafetyError("hardware trajectory exceeds configured segment count")
                max_delta = max(abs(value) for action in command["chunk_actions"] for value in action)
                if not is_model_chunk and max_delta > float(self.cfg["hardware_trajectory_max_delta_rad"]):
                    raise SafetyError("hardware trajectory exceeds delta limit")
                v = float(self.cfg["hardware_trajectory_max_velocity_rad_s"])
                a = float(self.cfg["hardware_trajectory_max_acceleration_rad_s2"])
                if is_model_chunk:
                    v = float(self.cfg["max_velocity_rad_s"])
                    a = float(self.cfg["max_acceleration_rad_s2"])
                planned = plan_chunk(
                    snapshot["q"], command["chunk_targets"],
                    interval_s=float(command["chunk_interval"]),
                    velocity_limit_rad_s=v,
                    acceleration_limit_rad_s2=a,
                    low=self.cfg["hardware_min"], high=self.cfg["hardware_max"],
                )
                if planned.duration_s > float(self.cfg["trajectory_duration_max_s"]):
                    maximum_duration = float(self.cfg.get("model_chunk_max_duration_s", self.cfg["trajectory_duration_max_s"])
                                             ) if is_model_chunk else float(self.cfg["trajectory_duration_max_s"])
                    if planned.duration_s > maximum_duration:
                        raise SafetyError("hardware trajectory exceeds maximum duration")
                if self.controller is None:
                    raise SafetyError("hardware trajectory controller unavailable")
                self.q = self.controller.state()
                if any(abs(x-y) > float(self.cfg["expected_state_tolerance_rad"])
                       for x, y in zip(self.q, snapshot["q"])):
                    raise SafetyError("robot state changed before trajectory execution")
                safe_command = dict(command)
                safe_command.update(
                    chunk_targets=planned.targets.tolist(),
                    chunk_durations=planned.segment_duration_s.tolist(),
                    chunk_velocities=planned.knot_velocity.tolist(),
                    chunk_accelerations=planned.knot_acceleration.tolist(),
                )
                self.controller.trajectory(safe_command)
                self.q = self.controller.state()
                if any(abs(x-y) > float(self.cfg["expected_state_tolerance_rad"])
                       for x, y in zip(self.q, planned.targets[-1])):
                    raise SafetyError("hardware trajectory end state differs from validated target")
                result = {
                    "executed": True, "valid": True, "q": list(self.q),
                    "target_q": planned.targets[-1].tolist(),
                    "duration_s": planned.duration_s, "mode": self.mode,
                }
            self._validated_commands.pop(command_id, None)
            self._consumed_commands[command_id] = time.monotonic()
            while len(self._consumed_commands) > 512:
                self._consumed_commands.popitem(last=False)
            if result["executed"]:
                self.actions_executed += 1
                self.last_action_at = time.monotonic()
            return result

    def queue_chunk(self, actions, interval_s, expected_q):
        with self.lock:
            hardware = self.mode == "hardware"
            if hardware and not (self.enable_motion and self.enable_hardware_closed_loop):
                raise SafetyError("hardware closed-loop execution is not enabled")
            if self.mode not in ("mock", "hardware") or self.controller is None:
                raise SafetyError("closed-loop trajectory queue requires simulator or gated hardware")
            start = joints(expected_q)
            tolerance = float(self.cfg["expected_state_tolerance_rad"])
            if hardware and self._simulator_queue_segments == 0:
                status = self.controller.closed_loop_status()
                if status["state"] != "idle":
                    raise SafetyError("hardware closed-loop controller is not idle")
                observed = self.controller.state()
                if any(abs(a - b) > tolerance for a, b in zip(start, observed)):
                    raise SafetyError("robot state changed before hardware closed-loop start")
                self._simulator_queue_endpoint = list(observed)
                start = list(observed)
            if any(abs(a - b) > tolerance for a, b in zip(start, self._simulator_queue_endpoint)):
                raise SafetyError("queued window does not continue from the simulator endpoint")
            checked = [joints(action) for action in actions]
            planned = plan_chunk(
                start, absolute_targets(start, checked), interval_s=float(interval_s),
                velocity_limit_rad_s=float(self.cfg["max_velocity_rad_s"]),
                acceleration_limit_rad_s2=float(self.cfg["max_acceleration_rad_s2"]),
                low=self.cfg["hardware_min" if hardware else "sim_min"],
                high=self.cfg["hardware_max" if hardware else "sim_max"],
            )
            validate_trajectory(
                planned,
                velocity_limit_rad_s=float(self.cfg["max_velocity_rad_s"]),
                acceleration_limit_rad_s2=float(self.cfg["max_acceleration_rad_s2"]),
            )
            command = {
                "chunk_targets": planned.targets.tolist(),
                "chunk_durations": planned.segment_duration_s.tolist(),
                "chunk_velocities": planned.knot_velocity.tolist(),
                "chunk_accelerations": planned.knot_acceleration.tolist(),
            }
            if hardware:
                status = self.controller.closed_loop_status()
                if status["state"] not in ("idle", "active"):
                    raise SafetyError("hardware closed-loop controller has already stopped")
            depth = self.controller.queue_trajectory(command, start)
            self._simulator_queue_endpoint = planned.targets[-1].tolist()
            self._simulator_queue_segments += len(checked)
            if not hardware:
                self._simulator_queue_durations.extend(planned.segment_duration_s.tolist())
            return {
                "queued": True, "depth": depth, "segments": len(checked),
                "target_q": self._simulator_queue_endpoint,
                "duration_s": planned.duration_s,
            }

    def closed_loop_status(self):
        with self.lock:
            if self.mode != "hardware" or self.controller is None:
                raise SafetyError("hardware closed-loop status is unavailable")
            result = self.controller.closed_loop_status()
            result["endpoint_q"] = list(self._simulator_queue_endpoint)
            return result

    def next_queued_segment(self):
        with self.lock:
            if self.mode != "mock" or self.controller is None or not self._simulator_queue_segments:
                raise SafetyError("simulator trajectory queue is empty")
            if self._simulator_queue_consume_active:
                raise SafetyError("simulator trajectory segment already executing")
            self._simulator_queue_consume_active = True
            duration_s = self._simulator_queue_durations[0]
            simulator_time_scale = float(self.cfg.get("_simulator_time_scale", 1.0))
        try:
            time.sleep(duration_s / simulator_time_scale)
            with self.lock:
                self.controller.next_queued_segment()
                self._simulator_queue_durations.popleft()
                self._simulator_queue_segments -= 1
                self.q = self.controller.state()
                return {"executed": True, "q": list(self.q),
                        "remaining_segments": self._simulator_queue_segments,
                        "duration_s": duration_s}
        finally:
            with self.lock:
                self._simulator_queue_consume_active = False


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
        maximum = 512 * 1024 if self.path.startswith("/trajectory") else 4096
        if not 0 < size <= maximum:
            raise ValueError(f"request body must contain at most {maximum} bytes")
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
            if self.path == "/trajectory/closed-loop-status":
                return self._json(200, self.server.backend.closed_loop_status())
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
            if self.path == "/trajectory/validate":
                return self._json(200, self.server.backend.validate_chunk(
                    body["actions"], float(body["action_interval_s"]),
                    body.get("expected_q"), body.get("state_id")))
            if self.path == "/trajectory/action":
                return self._json(200, self.server.backend.execute_chunk(
                    body["actions"], float(body["action_interval_s"]),
                    body.get("expected_q"), body.get("state_id"),
                    body.get("command_id")))
            if self.path == "/trajectory/queue":
                return self._json(200, self.server.backend.queue_chunk(
                    body["actions"], float(body["action_interval_s"]),
                    body["expected_q"]))
            if self.path == "/trajectory/queue-next":
                return self._json(200, self.server.backend.next_queued_segment())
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
    parser.add_argument("--simulator", action="store_true",
                        help="use the C++ simulator for mock trajectory execution")
    parser.add_argument("--simulator-time-scale", type=float, default=1.0,
                        help="accelerate mock-only queued timing by this factor")
    parser.add_argument("--enable-trajectory", action="store_true",
                        help="enable one-segment hardware trajectory motion")
    parser.add_argument("--enable-model-chunk", action="store_true",
                        help="enable one explicitly confirmed model-generated chunk")
    parser.add_argument("--enable-hardware-closed-loop", action="store_true",
                        help="enable appendable hardware closed-loop after explicit client confirmation")
    parser.add_argument("--enable-motion", action="store_true")
    args = parser.parse_args()
    net, cfg = config("network"), config("robot")
    if args.mode in ("read-only", "hardware") and not args.controller.exists():
        parser.error("controller executable not found; build robot/franka_controller")
    if args.mode in ("read-only", "hardware") and (
        cfg["hardware_min"] is None or cfg["hardware_max"] is None
    ):
        parser.error("hardware_min and hardware_max must be configured for hardware access")
    if args.enable_trajectory and (args.mode != "hardware" or not args.enable_motion):
        parser.error("--enable-trajectory requires hardware --enable-motion")
    if args.enable_model_chunk and (args.mode != "hardware" or not args.enable_motion):
        parser.error("--enable-model-chunk requires hardware --enable-motion")
    if args.enable_hardware_closed_loop and (
        args.mode != "hardware" or not args.enable_motion or not args.enable_model_chunk
    ):
        parser.error("--enable-hardware-closed-loop requires hardware --enable-motion --enable-model-chunk")
    if not math.isfinite(args.simulator_time_scale) or args.simulator_time_scale <= 0:
        parser.error("--simulator-time-scale must be finite and positive")
    if args.simulator_time_scale != 1.0 and not args.simulator:
        parser.error("--simulator-time-scale requires --simulator")
    cfg = dict(cfg)
    cfg["_enable_trajectory"] = bool(args.enable_trajectory)
    cfg["_enable_model_chunk"] = bool(args.enable_model_chunk)
    cfg["_enable_hardware_closed_loop"] = bool(args.enable_hardware_closed_loop)
    backend = RobotBackend(
        args.mode, cfg,
        executable=args.controller if args.mode in ("read-only", "hardware") or args.simulator else None,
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
