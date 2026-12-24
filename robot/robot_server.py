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
from .trajectory_safety import check_window, fit_knots


MODES = ("mock", "read-only", "dry-run", "hardware")


# Must match kPlannedStartTolerance in franka_controller.cpp.
PLANNED_START_TOLERANCE_RAD = 1e-5


class SafetyError(ValueError):
    pass


def split_model_action(action):
    if not isinstance(action, list) or len(action) not in (7, 8):
        raise SafetyError("model action must contain seven joints and optional gripper command")
    arm = joints(action[:7])
    gripper = None if len(action) == 7 else action[7]
    if gripper is not None and (
        type(gripper) not in (int, float)
        or not math.isfinite(gripper)
        or not -1.0 <= gripper <= 1.0
    ):
        raise SafetyError("normalized gripper command must be finite and within [-1, 1]")
    return arm, None if gripper is None else float(gripper)


def split_model_actions(actions):
    if not isinstance(actions, list) or not 1 <= len(actions) <= 64:
        raise SafetyError("trajectory chunk must contain 1 to 64 actions")
    split = [split_model_action(action) for action in actions]
    return [arm for arm, _ in split], [gripper for _, gripper in split]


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
        self.live = mode == "hardware"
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

    def robot_state(self):
        """Return measured q, desired q_d and the last command as separate vectors."""
        line = self._request("feedback")
        if line.startswith("error "):
            raise RuntimeError(f"closed-loop controller failed: {line[6:]}")
        fields = line.split()
        values = list(map(float, fields[:46]))
        if len(values) != 46:
            raise RuntimeError(
                f"controller returned {len(values)} state values, expected 46; "
                "rebuild franka_controller"
            )
        if not all(map(math.isfinite, values)) or values[44] not in (0, 1) or values[45] < 0:
            raise RuntimeError("invalid controller feedback")
        if self.live and abs(values[43] - 1) > 1e-6:
            raise RuntimeError("invalid measured end-effector pose")
        if len(fields) != 49:
            raise RuntimeError("missing feedback timestamps; rebuild franka_controller")
        self.arm_ns, self.executed_ns, self.progress_ns = map(int, fields[46:])
        return {"dq": joints(values[21:28]), "O_T_EE": values[28:44] if self.live else None,
                "collision": bool(values[44]), "feedback_age_s": values[45],
                "q": joints(values[:7]), "q_d": joints(values[7:14]),
                "q_command": joints(values[14:21])}

    def state(self):
        return self.robot_state()["q"]

    def gripper_state(self):
        values = self._request("gripper-feedback").split()
        if len(values) not in (3, 6) or values[1] not in ("0", "1"):
            raise RuntimeError(f"controller returned invalid gripper state: {' '.join(values)}")
        self.grip_ns = int(values[2])
        self.grip_timing = dict(zip(("grip_seq", "grip_gap_ns", "grip_read_ns"), map(int, values[3:])))
        width = float(values[0])
        if not math.isfinite(width) or width < 0:
            raise RuntimeError("controller returned invalid gripper width")
        return width / 2.0, values[1] == "1"

    def gripper(self, normalized_command):
        line = self._request(f"gripper {float(normalized_command):.17g}")
        if line not in ("open", "grasped", "grasp-failed"):
            raise RuntimeError(f"controller rejected gripper action: {line}")
        return line

    def move(self, action, _duration):
        line = self._request("move " + " ".join(map(str, action)))
        if line != "done":
            raise RuntimeError(f"controller rejected action: {line}")

    def trajectory(self, plan):
        targets = plan["chunk_targets"]
        durations = plan["chunk_durations"]
        velocities = plan["chunk_velocities"]
        accelerations = plan["chunk_accelerations"]
        values = [*map(str, joints(plan["chunk_start"])), str(len(targets))]
        for index, target in enumerate(targets):
            segment = [durations[index], *target,
                       *velocities[index], *velocities[index + 1],
                       *accelerations[index], *accelerations[index + 1]]
            values.extend(map(str, segment))
        line = self._request("trajectory " + " ".join(values))
        if line != "done":
            raise RuntimeError(f"controller rejected trajectory: {line}")

    def queue_trajectory(self, plan, start_q, deadline=None):
        targets = plan["chunk_targets"]
        durations = plan["chunk_durations"]
        velocities = plan["chunk_velocities"]
        accelerations = plan["chunk_accelerations"]
        events = plan.get("gripper_events", [0] * len(targets))
        backup = plan.get("stop_steps", 0)
        if backup and (deadline is None or not 1 <= backup < len(targets)):
            raise ValueError("invalid fallback size")
        values = [*joints(start_q), str(len(targets)-backup)]
        if backup:
            values.append(backup)
        for index, target in enumerate(targets):
            segment = [durations[index], *target,
                       *velocities[index], *velocities[index + 1],
                       *accelerations[index], *accelerations[index + 1]]
            values.extend([*segment, events[index]])
        prefix = "queue " if deadline is None else f"commit {deadline} "
        if backup:
            prefix = f"commit-stop {deadline} "
        line = self._request(prefix + " ".join(map(str, values)))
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
        fields = line.split()
        if len(fields) not in (8,10) or fields[0] not in ("active", "completed", "idle"):
            raise RuntimeError(f"controller returned invalid closed-loop status: {line}")
        accepted, executed = int(fields[5]), float(fields[6])
        suffix = int(fields[8]) if len(fields) == 10 else 0
        braking = len(fields) == 10 and fields[9] == "1"
        if (len(fields) == 10 and (fields[9] not in ("0","1") or not 1 <= suffix <= 64)
                or not 0 <= executed <= accepted + (suffix if braking else 0)
                or braking and executed < accepted):
            raise RuntimeError("invalid fallback progress")
        return {
            "state": fields[0], "depth": int(fields[1]), "capacity": int(fields[2]),
            "accepted_windows": int(fields[3]), "completed_windows": int(fields[4]),
            "accepted_steps": accepted, "executed_steps": min(executed,accepted),
            "remaining_s": float(fields[7]), "stop_steps": suffix, "braking": braking,
            "stop_executed_steps": executed-accepted if braking else 0,
        }

    def signal_stop(self):
        import signal
        self.process.send_signal(signal.SIGUSR1)

    def stop_loop(self):
        if self._request("closed-loop-stop") != "stopped":
            raise RuntimeError("controller stop not acknowledged")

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
                self.process.wait()
        for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
            stream.close()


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
        self.q_d = list(self.q)
        self.q_command = list(self.q)
        self.gripper_position_m = float(cfg.get("gripper_initial_position_m", 0.04))
        self.gripper_is_grasped = False
        self.stop_requested = threading.Event()
        self.stop_confirmed = False
        self.feedback = {"dq": [0.0] * 7, "O_T_EE": None, "collision": False,
                         "feedback_age_s": 0.0}
        self.lock = threading.RLock()
        self.actions = None
        self.controller = None
        if mode in ("read-only", "hardware"):
            self.controller = ControllerBridge(Path(executable), robot_ip, cfg)
            self._read_controller()
        elif mode == "mock" and executable:
            self.controller = ControllerBridge(Path(executable), robot_ip, cfg, mode="sim")
            self._read_controller()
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
        self._queue_window_ids = []
        self.task_id = None
        self._last_gripper_event = 0

    def _read_controller(self):
        reader = getattr(self.controller, "robot_state", None)
        if callable(reader):
            measured = reader()
            self.feedback.update({key: measured[key] for key in self.feedback if key in measured})
            if self.feedback["feedback_age_s"] > float(self.cfg["max_age_s"]):
                raise SafetyError("stale controller feedback")
            if self.feedback["collision"]:
                self.stop_requested.set()
            self.q, self.q_d = measured["q"], measured["q_d"]
            self.q_command = measured["q_command"]
        else:
            self.feedback["feedback_age_s"] = 0.0
            self.q = self.controller.state()
            self.q_d = self.q_command = list(self.q)

    def _set_mock_position(self, q):
        self.q, self.q_d, self.q_command = list(q), list(q), list(q)

    def _plan(self, start, targets, interval_s, *, hardware, velocity=None, acceleration=None):
        """Plan and check exactly the curve the controller will interpolate."""
        velocity = float(self.cfg["max_velocity_rad_s"] if velocity is None else velocity)
        acceleration = float(
            self.cfg["max_acceleration_rad_s2"] if acceleration is None else acceleration)
        low = self.cfg["hardware_min" if hardware else "sim_min"]
        high = self.cfg["hardware_max" if hardware else "sim_max"]
        planned = plan_chunk(
            start, targets, interval_s=float(interval_s),
            velocity_limit_rad_s=velocity, acceleration_limit_rad_s2=acceleration,
            low=low, high=high,
            preserve_timing=bool(self.cfg.get("preserve_model_timing", True)),
        )
        validate_trajectory(
            planned, velocity_limit_rad_s=velocity, acceleration_limit_rad_s2=acceleration,
            low=low, high=high,
        )
        return planned

    def _check_interval(self, interval_s):
        if not math.isclose(float(interval_s), float(self.cfg["model_action_interval_s"]),
                            rel_tol=0.01, abs_tol=1e-6):
            raise SafetyError("trajectory interval disagrees with model configuration")

    def close(self):
        if self.controller:
            try:
                if self.mode == "hardware" and self._queue_window_ids and not self.stop_confirmed:
                    self.stop_loop()
            finally:
                self.controller.close()

    def _remember_state(self, q):
        self._state_sequence += 1
        state_id = str(self._state_sequence)
        snapshot = {
            **self.feedback,
            "feedback_source": "measured" if self.mode in ("hardware", "read-only") else "simulated",
            "q": list(q),
            "q_d": list(self.q_d),
            "q_command": list(self.q_command),
            "gripper_position_m": float(self.gripper_position_m),
            "gripper_width_m": float(self.gripper_position_m) * 2.0,
            "gripper_is_grasped": bool(self.gripper_is_grasped),
            "mode": self.mode,
            "motion_enabled": self.mode == "hardware" and self.enable_motion and not self.stop_requested.is_set(),
            "task_id": self.task_id,
            "stop_requested": self.stop_requested.is_set(),
            "stop_confirmed": self.stop_confirmed,
            "timestamp": time.time(),
            "state_id": state_id,
            "created_mono": time.monotonic(),
        }
        self._state_snapshots[state_id] = snapshot
        while len(self._state_snapshots) > 64:
            self._state_snapshots.popitem(last=False)
        return {key: value for key, value in snapshot.items() if key != "created_mono"}

    def stop_loop(self):
        self.stop_requested.set()
        with self.lock:
            self._validated_commands.clear()
            if self.controller and not self.stop_confirmed:
                self.controller.stop_loop()
            self.stop_confirmed = True
            return {"state": "stopped", "stop_confirmed": True}

    def _allow_motion(self):
        if self.stop_requested.is_set():
            raise SafetyError("stop latched; restart required")

    def _snapshot(self, state_id, expected_q):
        snapshot = self._state_snapshots.get(str(state_id))
        if snapshot is None:
            raise SafetyError("unknown or expired robot state snapshot")
        if expected_q is not None:
            expected = joints(expected_q)
            tolerance = float(self.cfg["expected_state_tolerance_rad"])
            if any(abs(a - b) > tolerance for a, b in zip(snapshot["q"], expected)):
                raise SafetyError("expected_q disagrees with the selected state snapshot")
        age = time.monotonic() - float(snapshot["created_mono"]) + snapshot["feedback_age_s"]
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
                self._read_controller()
                arm_read = time.monotonic()
                # Read next to q: the gripper query below can take much longer.
                progress = self._closed_loop_progress() if self._queue_window_ids else None
                gripper_state = getattr(self.controller, "gripper_state", None)
                if callable(gripper_state):
                    self.gripper_position_m, self.gripper_is_grasped = gripper_state()
                self.feedback["feedback_age_s"] += time.monotonic() - arm_read
                if self.feedback["feedback_age_s"] > float(self.cfg["max_age_s"]):
                    raise SafetyError("state expired while reading gripper")
            result = self._remember_state(self.q)
            now = time.monotonic_ns()
            arm_ns = getattr(self.controller, "arm_ns", now)
            grip_ns = getattr(self.controller, "grip_ns", now)
            if not 0 <= now-grip_ns <= float(self.cfg["max_age_s"])*1e9:
                raise SafetyError("gripper feedback stale")
            if self.mode == "read-only":
                result.update(getattr(self.controller, "grip_timing", {}), state_ready_ns=now)
            result.update(arm_ns=arm_ns, grip_ns=grip_ns, run_id="", queue_version=0,
                          progress_ns=getattr(self.controller, "progress_ns", 0) or arm_ns,
                          accepted_steps=0, executed_ns=0, progress_valid=True)
            if self.controller and progress is not None:
                executed = round((progress.get("executed_steps", 0)+progress.get("stop_executed_steps",0))*50_000_000)
                sampled = getattr(self.controller, "executed_ns", executed) if self.mode == "hardware" else executed
                accepted = progress.get("accepted_steps",0)
                brake_ns = max(0,sampled-accepted*50_000_000) if progress.get("braking") else 0
                result.update(accepted_steps=accepted, stop_executed_ns=brake_ns,
                              executed_ns=sampled-brake_ns, progress_valid=abs(sampled-executed)<=5_000_000)
                result["closed_loop"] = progress
            return result

    def status(self):
        with self.lock:
            controller_status = "not-running"
            if self.controller:
                controller_status = "running" if self.controller.process.poll() is None else "failed"
            return {
                "mode": self.mode,
                "motion_enabled": self.mode == "hardware" and self.enable_motion and not self.stop_requested.is_set(),
                "stop_requested": self.stop_requested.is_set(),
                "stop_confirmed": self.stop_confirmed,
                "controller_status": controller_status,
                "realtime_task_id": self.actions.task_id if self.actions else None,
                "closed_loop_ready": bool(
                    self.mode == "hardware" and self.enable_motion and self.enable_model_chunk
                    and self.enable_hardware_closed_loop and self.cfg.get("closed_loop_enabled")
                    and self.cfg.get("hardware_jerk_rad_s3") and self.cfg.get("collision_scene")
                    and not self.stop_requested.is_set() and not self._queue_window_ids),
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
            self._allow_motion()
            if self._queue_window_ids:
                raise SafetyError("controller reserved by closed-loop queue")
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
                self._read_controller()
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
                self._allow_motion()
                self.controller.move(action, duration)
                self._read_controller()
            else:
                self._set_mock_position(target)
            self.actions_executed += 1
            self.last_action_at = time.monotonic()
            return {"executed": True, "valid": True, "q": list(self.q),
                    "target_q": target, "mode": self.mode}

    def validate_chunk(self, actions, interval_s, expected_q=None, state_id=None):
        with self.lock:
            if state_id is None or expected_q is None:
                raise SafetyError("trajectory validation requires expected_q and state_id")
            arm_actions, gripper_commands = split_model_actions(actions)
            snapshot = self._snapshot(state_id, expected_q)
            self._check_interval(interval_s)
            checked = [joints(action) for action in arm_actions]
            targets = absolute_targets(snapshot["q"], checked)
            hardware = self.mode in ("read-only", "hardware")
            # Targets are relative to the measured q; the controller interpolates
            # from q_d, so that is where the checked curve has to start.
            planned = self._plan(snapshot["q_d"], targets, interval_s, hardware=hardware)
            command_id = uuid.uuid4().hex
            self._validated_commands[command_id] = {
                "chunk_actions": checked,
                "chunk_gripper_commands": gripper_commands,
                "chunk_interval": float(interval_s),
                "chunk_start": planned.start.tolist(),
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

    def _execute_gripper(self, commands):
        commands = [value for value in commands if value is not None]
        if not commands:
            return None
        command = commands[-1]
        close_threshold = float(self.cfg.get("gripper_close_threshold", -0.25))
        open_threshold = float(self.cfg.get("gripper_open_threshold", 0.25))
        if command <= close_threshold:
            target = "close"
        elif command >= open_threshold:
            target = "open"
        else:
            return {"action": "hold", "command": command, "confirmed": True}
        if self.mode in ("read-only", "dry-run"):
            return {"action": target, "command": command, "confirmed": False, "executed": False}
        if self.controller:
            self._allow_motion()
            outcome = self.controller.gripper(command)
            self.gripper_position_m, self.gripper_is_grasped = self.controller.gripper_state()
            if target == "close" and outcome != "grasped":
                raise SafetyError(f"gripper grasp was not confirmed: {outcome}")
            return {"action": target, "command": command, "confirmed": True,
                    "executed": True, "controller_result": outcome}
        open_position = float(self.cfg.get("gripper_open_position_m", 0.04))
        if target == "open":
            self.gripper_position_m = open_position
            self.gripper_is_grasped = False
        else:
            self.gripper_position_m = 0.0
            self.gripper_is_grasped = True
        return {"action": target, "command": command, "confirmed": True, "executed": True}

    def execute_chunk(self, actions, interval_s, expected_q=None, state_id=None, command_id=None):
        with self.lock:
            self._allow_motion()
            if self._queue_window_ids:
                raise SafetyError("controller reserved by closed-loop queue")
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
            checked, gripper_commands = split_model_actions(actions)
            if (command.get("chunk_actions") != checked
                    or command.get("chunk_gripper_commands") != gripper_commands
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
                    self._allow_motion()
                    self.controller.trajectory(command)
                    self._read_controller()
                    if any(abs(a - b) > float(self.cfg["expected_state_tolerance_rad"])
                           for a, b in zip(self.q, command["chunk_targets"][-1])):
                        raise SafetyError("simulator trajectory end state differs from validated target")
                else:
                    self._set_mock_position(command["chunk_targets"][-1])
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
                planned = self._plan(
                    command["chunk_start"], command["chunk_targets"],
                    command["chunk_interval"], hardware=True, velocity=v, acceleration=a,
                )
                if planned.duration_s > float(self.cfg["trajectory_duration_max_s"]):
                    maximum_duration = float(self.cfg.get(
                        "model_chunk_max_duration_s", self.cfg["trajectory_duration_max_s"]
                    )) if is_model_chunk else float(self.cfg["trajectory_duration_max_s"])
                    if planned.duration_s > maximum_duration:
                        raise SafetyError("hardware trajectory exceeds maximum duration")
                if self.controller is None:
                    raise SafetyError("hardware trajectory controller unavailable")
                self._read_controller()
                if any(abs(x-y) > float(self.cfg["expected_state_tolerance_rad"])
                       for x, y in zip(self.q, snapshot["q"])):
                    raise SafetyError("robot state changed before trajectory execution")
                if any(abs(x-y) > PLANNED_START_TOLERANCE_RAD
                       for x, y in zip(self.q_d, command["chunk_start"])):
                    raise SafetyError(
                        "desired joint position changed since validation; validate again")
                safe_command = dict(command)
                safe_command.update(
                    chunk_start=planned.start.tolist(),
                    chunk_targets=planned.targets.tolist(),
                    chunk_durations=planned.segment_duration_s.tolist(),
                    chunk_velocities=planned.knot_velocity.tolist(),
                    chunk_accelerations=planned.knot_acceleration.tolist(),
                )
                if is_model_chunk:
                    check_window(planned, self.cfg, True)
                self._allow_motion()
                self.controller.trajectory(safe_command)
                self._read_controller()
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
            gripper_result = self._execute_gripper(command.get("chunk_gripper_commands", []))
            if gripper_result is not None:
                result["gripper_result"] = gripper_result
                result["gripper_position_m"] = self.gripper_position_m
                result["gripper_is_grasped"] = self.gripper_is_grasped
            if result["executed"]:
                self.actions_executed += 1
                self.last_action_at = time.monotonic()
            return result

    def queue_chunk(self, actions, interval_s, expected_q, window_id=None, task_id=None):
        """Append one window. Its targets are expected_q plus the accumulated deltas.

        For the first window expected_q is the measured position the prediction was
        based on; for later windows it must be the endpoint of the queued trajectory.
        """
        with self.lock:
            self._allow_motion()
            hardware = self.mode == "hardware"
            if hardware and not (self.enable_motion and self.enable_model_chunk
                                 and self.enable_hardware_closed_loop and self.cfg.get("closed_loop_enabled")):
                raise SafetyError("hardware closed-loop execution is not enabled")
            if self.mode not in ("mock", "hardware") or self.controller is None:
                raise SafetyError("closed-loop trajectory queue requires simulator or gated hardware")
            if hardware and (not isinstance(task_id, str) or not task_id):
                raise SafetyError("hardware queue requires a task id")
            if self._queue_window_ids and self.task_id != task_id:
                raise SafetyError("queue belongs to another task")
            self._check_interval(interval_s)
            expected = joints(expected_q)
            window_id = uuid.uuid4().hex if window_id is None else str(window_id)
            if window_id in self._queue_window_ids:
                raise SafetyError("duplicate closed-loop window rejected")
            if not self._queue_window_ids:
                if hardware and self.controller.closed_loop_status()["state"] != "idle":
                    raise SafetyError("hardware closed-loop controller is not idle")
                self._read_controller()
                tolerance = float(self.cfg["expected_state_tolerance_rad"])
                if any(abs(a - b) > tolerance for a, b in zip(expected, self.q)):
                    raise SafetyError("robot state changed before closed-loop start")
                start = list(self.q_d)
            else:
                start = list(self._simulator_queue_endpoint)
                if any(abs(a - b) > 1e-9 for a, b in zip(expected, start)):
                    raise SafetyError("queued window does not continue from the queued endpoint")
            checked, gripper_commands = split_model_actions(actions)
            last = self._last_gripper_event
            events = []
            if hardware and any(g is None for g in gripper_commands) and any(
                    g is not None for g in gripper_commands):
                raise SafetyError("inconsistent gripper dimension")
            for g in gripper_commands:
                event = 0
                if g is not None:
                    if g <= self.cfg["gripper_close_threshold"]:
                        event = -1
                    elif g >= self.cfg["gripper_open_threshold"]:
                        event = 1
                events.append(event if event != last else 0)
                last = event or last
            if hardware and any(events) and not self.cfg.get("_enable_timed_gripper"):
                raise SafetyError("timed hardware gripper requires separate permission")
            if hardware and not self.cfg.get("preserve_model_timing", True):
                raise SafetyError("hardware queue requires native timing")
            prefix = "hardware" if hardware else "sim"
            raw = absolute_targets(expected, checked)
            targets = fit_knots(start, raw, float(self.cfg.get("fit_max_error_rad", 0)),
                                self.cfg[prefix+"_min"], self.cfg[prefix+"_max"])
            if hardware:
                previous = start
                for target in targets:
                    if any(abs(a-b) > float(self.cfg["max_delta_rad"]) for a,b in zip(target, previous)):
                        raise SafetyError("queued joint increment exceeds max_delta_rad")
                    previous = target
            planned = self._plan(start, targets, interval_s, hardware=hardware)
            check_window(planned, self.cfg, hardware)
            if planned.duration_s > float(self.cfg.get(
                    "model_chunk_max_duration_s", self.cfg["trajectory_duration_max_s"])):
                raise SafetyError("queued window exceeds maximum duration")
            command = {
                "gripper_events": events,
                "chunk_targets": planned.targets.tolist(),
                "chunk_durations": planned.segment_duration_s.tolist(),
                "chunk_velocities": planned.knot_velocity.tolist(),
                "chunk_accelerations": planned.knot_acceleration.tolist(),
            }
            if hardware:
                status = self.controller.closed_loop_status()
                if status["state"] not in ("idle", "active"):
                    raise SafetyError("hardware closed-loop controller has already stopped")
            self._allow_motion()
            depth = self.controller.queue_trajectory(command, start)
            self.task_id = task_id
            self._last_gripper_event = last
            self._queue_window_ids.append(window_id)
            self._simulator_queue_endpoint = planned.targets[-1].tolist()
            self._simulator_queue_segments += len(checked)
            if not hardware:
                self._simulator_queue_durations.extend(planned.segment_duration_s.tolist())
            return {
                "queued": True, "depth": depth, "segments": len(checked),
                "targets_q": command["chunk_targets"], "gripper_events": events,
                "fit_error_rad": float(abs(planned.targets - raw).max()),
                "window_id": window_id,
                "accepted_windows": len(self._queue_window_ids),
                "target_q": self._simulator_queue_endpoint,
                "duration_s": planned.duration_s,
            }

    def heartbeat(self, task_id):
        with self.lock:
            self._allow_motion()
            if not self.task_id or self.task_id != task_id or self.mode != "hardware":
                raise SafetyError("invalid heartbeat task")
            if self.controller._request("heartbeat") != "ok":
                raise SafetyError("heartbeat rejected")
            return self._closed_loop_progress()

    def _closed_loop_progress(self):
        if self.stop_requested.is_set():
            return {"state": "stopped" if self.stop_confirmed else "stopping",
                    "stop_confirmed": self.stop_confirmed}
        result = self.controller.closed_loop_status()
        if self.mode == "mock":
            # The simulator has no realtime thread; derive the state from its queue.
            if result["accepted_windows"]:
                result["state"] = ("active" if self._simulator_queue_segments else "completed")
            result["remaining_s"] /= float(self.cfg.get("_simulator_time_scale", 1.0))
        result["completed_window_ids"] = self._queue_window_ids[:result["completed_windows"]]
        result["endpoint_q"] = list(self._simulator_queue_endpoint)
        return result

    def closed_loop_status(self):
        with self.lock:
            if self.mode not in ("mock", "hardware") or self.controller is None:
                raise SafetyError("closed-loop status is unavailable")
            return self._closed_loop_progress()

    def next_queued_segment(self):
        with self.lock:
            self._allow_motion()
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
                self._allow_motion()
                self.controller.next_queued_segment()
                self._simulator_queue_durations.popleft()
                self._simulator_queue_segments -= 1
                self._read_controller()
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
        maximum = 512 * 1024 if self.path.startswith(("/trajectory","/realtime/")) else 4096
        if not 0 < size <= maximum:
            raise ValueError(f"request body must contain at most {maximum} bytes")
        return json.loads(self.rfile.read(size))

    def _action(self, body):
        action = body.get("action", body.get("delta"))
        duration = float(body.get("duration_s", body.get("duration")))
        return joints(action), duration

    def do_GET(self):
        try:
            if self.path == "/clock":
                return self._json(200, {"panda_ns": time.monotonic_ns()})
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
            actions = self.server.backend.actions
            if self.path.startswith("/realtime/"):
                from realtime import CONTROL_OPS, VERSION, unpack, wire
                op = self.path[len("/realtime/"):]
                if (not actions or op not in CONTROL_OPS or body["protocol"] != VERSION
                        or actions.task_id != body["task_id"]):
                    raise SafetyError("realtime session unavailable")
                result = getattr(actions,op)(*unpack(body["args"]))
                return self._json(200,dict(protocol=VERSION,task_id=actions.task_id,result=wire(result)))
            if actions and self.path in ("/action","/move","/trajectory/action","/trajectory/queue"):
                raise SafetyError("controller reserved for approved realtime candidates")
            if actions and self.path == "/trajectory/stop":
                from realtime import wire
                return self._json(200,wire(actions.request_stop("manual")))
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
            if self.path == "/trajectory/heartbeat":
                return self._json(200, self.server.backend.heartbeat(body["task_id"]))
            if self.path == "/trajectory/stop":
                return self._json(200, self.server.backend.stop_loop())
            if self.path == "/trajectory/queue":
                return self._json(200, self.server.backend.queue_chunk(
                    body["actions"], float(body["action_interval_s"]),
                    body["expected_q"], body.get("window_id"), body.get("task_id")))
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
    parser.add_argument("--enable-timed-gripper", action="store_true")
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
    if args.enable_timed_gripper and not args.enable_hardware_closed_loop:
        parser.error("--enable-timed-gripper requires --enable-hardware-closed-loop")
    cfg["_enable_timed_gripper"] = args.enable_timed_gripper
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
