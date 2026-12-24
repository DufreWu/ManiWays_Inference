import argparse
from contextlib import closing, nullcontext, ExitStack
import json
import math
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener, ProxyHandler
import uuid

from common import config, ROOT
import yaml

from .action_buffer import ActionBuffer
from .buffers import ObservationProcessor
from .task_monitor import TaskMonitor
from .camera_capture import Cameras
from .closed_loop import (
    HardwareClosedLoopRunner, Prediction, SimulatorConsumer, targets_from_deltas, validate_reply,
)
from .maniways_h64_adapter import native_h64_actions
from .observation_manager import observe, require_live_cameras
from .robot_client import InvalidGripperPrediction, RobotClient, RobotClientError


class TimingRejected(SystemExit):
    """Only a completed offline comparison may continue to the next dry-run sample."""


def _preview_chunk(client, actions, interval, state, cfg, observed_q):
    """Keep the server verdict authoritative, even for an offline comparison."""
    try:
        return client.validate_chunk(actions, interval, state["q"], state["state_id"])
    except RobotClientError as exc:
        if "timing is dynamically infeasible" not in str(exc):
            raise
        print(f"Native timing rejected: {exc}", flush=True)

    from robot.trajectory_planner import absolute_targets, plan_chunk, validate_trajectory

    prefix = "hardware" if state["mode"] in ("read-only", "hardware") else "sim"
    limits = dict(low=cfg[prefix + "_min"], high=cfg[prefix + "_max"],
                  velocity_limit_rad_s=float(cfg["max_velocity_rad_s"]),
                  acceleration_limit_rad_s2=float(cfg["max_acceleration_rad_s2"]))
    targets = absolute_targets(state["q"], [row[:7] for row in actions])
    # Match the server: deltas reference measured q, interpolation starts at q_d.
    print("First step (rad)   obs_q    fresh_q        q_d  model_delta  plan_target  target-q_d",
          flush=True)
    for j, target in enumerate(targets[0]):
        desired = state["q_d"][j]
        print(f"J{j+1}            {observed_q[j]:+.6f}  {state['q'][j]:+.6f}  "
              f"{desired:+.6f}    {actions[0][j]:+.6f}    {target:+.6f}   "
              f"{target-desired:+.6f}", flush=True)
    try:
        plan_chunk(state["q_d"], targets, interval_s=interval, preserve_timing=True, **limits)
    except ValueError as exc:
        print(f"Jetson local check: {exc}", flush=True)
    else:
        raise SystemExit("Local timing check differs from server. Check both robot.yaml files.")
    try:
        preview = plan_chunk(state["q_d"], targets, interval_s=interval, **limits)
        if preview.duration_s > float(cfg["model_chunk_max_duration_s"]):
            raise ValueError(f"duration {preview.duration_s:.3f}s exceeds local chunk limit")
        validate_trajectory(preview, **limits)
    except ValueError as exc:
        raise SystemExit(f"Offline preview failed: {exc}") from None
    raise TimingRejected(
        f"Offline preview only (Jetson limits): {interval * len(actions):.3f}s -> "
        f"{preview.duration_s:.3f}s, {preview.segment_duration_s[0]:.6f}s/step. "
        "Original trajectory rejected. No retimed commands sent."
    )


def _pickcube_preview_actions(actions):
    """Bound small gripper overshoots only for non-executing dry-run previews."""
    if any(not isinstance(row, list) or len(row) != 8 for row in actions):
        raise ValueError("expected eight values per PickCube action")
    raw = [row[7] for row in actions]
    # Leave invalid chunks intact for RobotClient's step-specific rejection.
    if any(type(g) not in (int, float) or not -1.01 <= g <= 1.01 for g in raw):
        return actions
    count = sum(abs(g) > 1 for g in raw)
    if not count:
        return actions
    print(f"PickCube dry-run only: clipped {count}/{len(raw)} gripper values "
          f"to [-1, 1]; raw range=[{min(raw)}, {max(raw)}]", flush=True)
    return [row[:7] + [max(-1.0, min(1.0, row[7]))] for row in actions]


def infer(http, url, observation, timeout_s):
    request = Request(url, json.dumps(observation).encode(),
                      {"Content-Type": "application/json"})
    try:
        with http.open(request, timeout=timeout_s) as response:
            return json.loads(response.read(65536))
    except HTTPError as exc:
        detail = exc.read(65536).decode(errors="replace")
        try:
            detail = json.loads(detail).get("error", detail)
        except json.JSONDecodeError:
            pass
        raise RuntimeError(f"inference server failed ({exc.code}): {detail}") from exc
    except (URLError, TimeoutError, OSError) as exc:
        import socket
        if isinstance(getattr(exc, "reason", exc), (socket.timeout, TimeoutError)):
            raise TimeoutError(f"inference timeout after {timeout_s:.1f}s") from exc
        raise RuntimeError(f"inference request failed after {timeout_s:.1f}s: {exc}") from exc


def standard_actions(reply, request_id, task_id):
    """Validate benchmark wire data. No trajectory construction or submission."""
    if (reply.get("model_mode") != "standard-rdt-1b"
            or reply.get("action_semantics") != "joint_delta_rad_plus_gripper"
            or reply.get("action_interval_s") != .05):
        raise ValueError("expected standard RDT-1B H64x8 at 20 Hz")
    native_h64_actions(reply)
    return validate_reply(reply, request_id=request_id, task_id=task_id, interval_s=.05)


def _inference_status(http, inference_url, *, strict=False):
    """Return the server's self-description, or None for servers without /status."""
    status_url = inference_url.rsplit("/infer", 1)[0] + "/status"
    try:
        with http.open(Request(status_url), timeout=3 if strict else 0.5) as response:
            return json.loads(response.read(65536))
    except Exception as exc:
        if strict:
            raise RuntimeError(f"GET {status_url} failed: {exc}") from exc
        return None


def _inference_timeout(status, default):
    if status is not None and status.get("model_mode") == "standard-rdt-1b":
        cfg = yaml.safe_load((ROOT / "config" / "model_standard_rdt.yaml").read_text())
        return float(cfg.get("inference", {}).get("http_timeout_s", 120.0))
    return float(config("model").get("inference", {}).get("http_timeout_s", default))


class TaskSession:
    """One task: a fixed task id and instruction, and one style z throughout."""

    def __init__(self, cameras, robot_client, instruction, infer_fn, *, camera_cfg, robot_cfg,
                 require_live, processor=None):
        self.processor = processor
        self.cameras = cameras
        self.robot_client = robot_client
        self.instruction = instruction
        self.infer_fn = infer_fn
        self.camera_cfg = camera_cfg
        self.robot_cfg = robot_cfg
        self.require_live = require_live
        self.task_id = uuid.uuid4().hex
        self.style = None
        self.model_mode = None
        self.observed = False

    def request(self):
        interval_s = float(self.robot_cfg["model_action_interval_s"])
        # Only the first observation of a task has no history.
        timing = {} if not self.observed else {
            "interval_s": interval_s,
            # Free-running cameras can be off by up to one frame period.
            "tolerance_s": 1.0 / float(self.camera_cfg["fps"]),
        }
        if self.processor is None:
            started, obs, progress = observe(
                self.cameras, self.robot_client, self.instruction, **timing)
        else:
            started, obs, progress = self.processor.observe(self.instruction, self.observed)
        if self.require_live:
            require_live_cameras(
                obs["camera_metadata"], self.camera_cfg, float(self.robot_cfg["max_age_s"]))
        self.observed = True
        obs["task_id"] = self.task_id
        reply = self.infer_fn(obs)
        mode = reply.get("model_mode")
        if self.model_mode is not None and self.model_mode != mode:
            raise ValueError("model mode changed within task")
        self.model_mode = mode
        style = reply.get("style_z")
        if mode == "pickcube":
            if reply.get("id") != obs["id"] or reply.get("task_id") != self.task_id:
                raise ValueError("PickCube request or task mismatch")
            native_h64_actions(reply)
            if not isinstance(style, list) or not style or not all(
                    type(z) in (float, int) and math.isfinite(z) for z in style):
                raise ValueError("missing or invalid PickCube style z")
        elif self.require_live and self.processor is not None:
            raise ValueError("physical closed loop requires PickCube")
        if self.style is not None and style != self.style:
            raise ValueError("inference server changed the style z within one task")
        self.style = style
        return started, obs, progress, reply

    def predict(self):
        """Request one closed-loop prediction and express it as absolute targets."""
        started, obs, progress, reply = self.request()
        actions = validate_reply(
            reply, request_id=obs["id"], task_id=self.task_id,
            interval_s=float(self.robot_cfg["model_action_interval_s"]))
        print("VLA prediction", obs["id"], "task", self.task_id, "q", obs["q"],
              "executed_steps", None if progress is None else progress["executed_steps"],
              "style_z", reply.get("style_z"), flush=True)
        return Prediction(
            request_id=obs["id"], targets=targets_from_deltas(obs["q"], actions),
            interval_s=float(reply["action_interval_s"]), observed_q=obs["q"],
            observed_mono=started,
            executed_steps=None if progress is None else progress["executed_steps"],
            accepted_steps=None if progress is None else progress["accepted_steps"],
        )


def run_realtime(robot, cameras, task, observation, manager, url, log, *, timeout_s=2.):
    """Integration entry for A. Panda must already own the same task and guard."""
    import time
    from .buffers import Streams
    from .rdt_async import AsyncRDT
    from .robot_client import RealtimeClient
    status = robot.status()
    if status["realtime_task_id"] != task["task_id"]:
        raise ValueError("Panda task mismatch")
    live = status["mode"] == "hardware"
    if live:
        if not (status["closed_loop_ready"] and status["motion_enabled"]
                and all(getattr(m,"hardware_ready",False) for m in (manager,observation))):
            raise ValueError("live modules or permissions unavailable")
        if input("PHYSICAL MOTION. Type EXECUTE to start a fresh task: ").strip() != "EXECUTE":
            return
    control = RealtimeClient(robot,task["task_id"])
    http = build_opener(ProxyHandler({}))
    with Streams(cameras,control,robot.clock_mapping(),config("camera")["serial_numbers"],
                 task["calib_id"], low_latency=True) as streams:
        deadline = time.monotonic()+timeout_s
        while not streams.failure:
            if time.monotonic() >= deadline:
                raise TimeoutError("stream startup")
            if streams.states.read(0,streams.now()) and all(streams.images.read(0,streams.now())[0].values()):
                break
            time.sleep(.005)
        if streams.failure:
            raise streams.failure
        model = AsyncRDT(lambda obs: infer(http,url,obs,timeout_s))
        return HardwareClosedLoopRunner.from_modules(streams,control,model,observation,manager,
                dict(task,live=live),config("robot"),log).run()


def run_closed_loop(args, status, robot, robot_client, new_task, window_steps):
    effective_steps = window_steps or int(robot["closed_loop_execution_window_steps"])
    tolerance = float(robot["expected_state_tolerance_rad"])
    if args.hardware_closed_loop:
        if not status.get("closed_loop_ready"):
            raise RuntimeError("Panda2018 hardware closed-loop gates or safety configuration missing")
        # Preview only: its scene is outdated by the time the operator answers.
        preview = new_task().predict()
        print("VLA closed-loop preview", preview.request_id, "target_q",
              preview.targets[min(effective_steps, len(preview.targets)) - 1][:7], flush=True)
        print("WARNING: This requests PHYSICAL CLOSED-LOOP MOTION.")
        print("The first window is predicted again from a new observation after confirmation.")
        try:
            confirmation = input("Type EXECUTE exactly to continue: ").strip()
        except (EOFError, KeyboardInterrupt):
            confirmation = ""
        if confirmation != "EXECUTE":
            print("Cancelled: no hardware closed-loop window was sent.", flush=True)
            return
        mode = robot_client.status()
        if mode.get("mode") != "hardware" or not mode.get("motion_enabled"):
            raise ValueError("hardware motion permission changed after confirmation")
    # A new task: z is drawn from the scene the robot actually starts in.
    task = new_task()

    def append_window(window, start):
        queued = robot_client.queue_chunk(
            window.actions, window.interval_s, start, window_id=window.request_id, task_id=task.task_id)
        if (queued.get("window_id") != window.request_id or queued.get("queued") is not True
                or queued.get("segments") != len(window.actions)
                or queued.get("accepted_windows") != len(runner.window_ids)+1
                or "targets_q" not in queued):
            raise RuntimeError("incomplete or mismatched controller receipt")
        monitor.update("running", windows=queued["accepted_windows"], style_z=task.style,
                       fit_error_rad=queued["fit_error_rad"])
        print("VLA closed-loop queued", window.request_id, "steps", len(window.actions),
              "depth", queued["depth"], "duration_s", queued["duration_s"],
              "target_q", queued["target_q"], flush=True)
        return queued

    consumer = (nullcontext() if args.hardware_closed_loop else
                SimulatorConsumer(robot_client.next_queued_segment, robot_client.closed_loop_status))
    with TaskMonitor(task.task_id) as monitor, consumer:
        runner = HardwareClosedLoopRunner(
            task.predict, append_window,
            (lambda: robot_client.heartbeat(task.task_id)) if args.hardware_closed_loop else consumer.status,
            effective_steps, args.steps,
            interval_s=float(robot["model_action_interval_s"]),
            prefetch_steps=int(robot["closed_loop_prefetch_steps"]),
            stop_loop=robot_client.stop_loop, health_check=task.processor.check,
            max_observation_age_s=float(robot["closed_loop_max_observation_age_s"]),
        )
        completed = runner.run()
        final_state = robot_client.state()
        monitor.finish(final_state, runner.endpoint, tolerance)
    print(status["mode"], "task", task.task_id, "closed_loop_windows", completed,
          "window_steps", effective_steps, "final_q", final_state["q"], "executed", True,
          "task_success", monitor.record["success"],
          flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true",
                        help="use localhost for both inference and robot servers")
    parser.add_argument("--cameras", action="store_true")
    parser.add_argument("--hardware", action="store_true",
                        help="require the robot server to be in hardware mode")
    parser.add_argument("--motion", action="store_true",
                        help="permit execution when the remote robot server is in hardware mode")
    parser.add_argument("--vla-single-step", action="store_true",
                        help="only preview/execute the first model action as one protected segment")
    parser.add_argument("--vla-chunk", action="store_true",
                        help="preview/execute one complete model-generated trajectory chunk")
    parser.add_argument("--closed-loop", action="store_true",
                        help="use rolling receding-horizon model execution windows")
    parser.add_argument("--hardware-closed-loop", action="store_true",
                        help="explicitly enable one confirmed physical closed-loop task")
    parser.add_argument("--execution-window-steps", type=int,
                        default=None,
                        help="number of model steps committed per closed-loop window")
    parser.add_argument("--dry-run", action="store_true",
                        help="validate actions without executing them")
    parser.add_argument("--trace-jsonl", help="append raw actions and state to a local dry-run trace")
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--instruction", default=config("model")["instruction"],
                        help="defaults to the checkpoint instruction in config/model.yaml")
    args = parser.parse_args()
    if args.trace_jsonl and (not args.dry_run or args.vla_chunk or args.vla_single_step):
        parser.error("--trace-jsonl requires plain --dry-run")
    if args.hardware and not args.cameras:
        parser.error("hardware requires --cameras")
    if args.motion and args.dry_run:
        parser.error("--motion and --dry-run cannot be combined")
    if args.vla_single_step and args.steps != 1:
        parser.error("--vla-single-step requires --steps 1")
    if args.vla_single_step and not args.hardware:
        parser.error("--vla-single-step requires --hardware")
    if args.vla_chunk and args.vla_single_step:
        parser.error("--vla-chunk and --vla-single-step cannot be combined")
    if args.vla_chunk and args.steps != 1:
        if not args.closed_loop:
            parser.error("--vla-chunk requires --steps 1")
    if args.closed_loop and args.dry_run:
        parser.error("--closed-loop submits windows; use --dry-run without --closed-loop")
    if args.closed_loop and not args.vla_chunk:
        parser.error("--closed-loop requires --vla-chunk")
    if args.hardware_closed_loop and not (args.closed_loop and args.vla_chunk
                                           and args.hardware and args.motion and args.cameras):
        parser.error("--hardware-closed-loop requires --closed-loop --vla-chunk --hardware --motion --cameras")
    if args.closed_loop and args.motion and not args.hardware_closed_loop:
        parser.error("hardware closed-loop requires explicit --hardware-closed-loop")
    window_steps = args.execution_window_steps
    if window_steps is not None and not 1 <= window_steps <= 64:
        parser.error("--execution-window-steps must be between 1 and 64")
    if args.steps < 1:
        parser.error("steps must be positive")

    net, robot = config("network"), config("robot")
    inference_host = "127.0.0.1" if args.local else net["server_ip"]
    robot_host = "127.0.0.1" if args.local else net["robot_server_ip"]
    inference_url = f"http://{inference_host}:{net['port']}/infer"
    http = build_opener(ProxyHandler({}))
    inference_status = _inference_status(http, inference_url)
    standard = (inference_status or {}).get("model_mode") == "standard-rdt-1b"
    if standard and (not args.dry_run or args.closed_loop or args.vla_chunk or args.vla_single_step):
        parser.error("standard RDT benchmark requires plain --dry-run")
    inference_timeout = _inference_timeout(inference_status, net["timeout_s"])
    expected_instruction = (inference_status or {}).get("instruction")
    if expected_instruction is not None and args.instruction != expected_instruction:
        parser.error(f"instruction does not match the loaded model; expected {expected_instruction!r}")
    robot_client = RobotClient(robot_host, net["robot_server_port"],
                               min(float(net["timeout_s"]),
                                   float(net["robot_timeout_s"])))
    status = robot_client.status()
    if args.vla_chunk and not args.closed_loop and status["mode"] not in ("hardware", "read-only"):
        parser.error(f"--vla-chunk requires robot server hardware or read-only mode, got {status['mode']!r}")
    if args.vla_chunk and status["mode"] == "read-only" and args.motion:
        parser.error("read-only VLA preview cannot be combined with --motion")
    if args.closed_loop and args.hardware_closed_loop and status["mode"] != "hardware":
        parser.error(f"hardware closed-loop requires hardware server mode, got {status['mode']!r}")
    if args.closed_loop and not args.hardware_closed_loop and status["mode"] != "mock":
        parser.error(f"closed-loop simulator requires robot server mock mode, got {status['mode']!r}")
    if args.hardware and status["mode"] != "hardware":
        parser.error(f"hardware requested but robot server mode is {status['mode']!r}")
    # The server decides whether motion is physical, not the --hardware flag.
    physical_motion = status["mode"] == "hardware" and args.motion
    if physical_motion and not args.cameras:
        parser.error("robot server is in hardware mode: --motion requires --cameras")
    if status["mode"] == "hardware" and not args.motion:
        print("hardware server detected; actions will be validated only", flush=True)

    print("VLA client: opening cameras", flush=True)
    camera_cfg = config("camera")
    if args.closed_loop:
        inference_timeout = min(inference_timeout, float(robot["closed_loop_max_observation_age_s"]))
    if args.cameras and (standard or (inference_status or {}).get("model_mode") == "pickcube"):
        camera_cfg = dict(camera_cfg, pickcube_lossless=True)
    if args.hardware_closed_loop and not camera_cfg.get("pickcube_lossless"):
        parser.error("physical closed loop requires a verified PickCube server")
    with closing(Cameras(camera_cfg, args.cameras)) as cameras, ExitStack() as stack:
        print("VLA client: cameras ready", flush=True)

        processor = None
        if args.closed_loop or (args.dry_run and camera_cfg.get("pickcube_lossless")):
            processor = stack.enter_context(ObservationProcessor(
                cameras, robot_client, camera_cfg, robot,
                physical_motion or (args.cameras and status["mode"] == "read-only")))

        def new_task():
            return TaskSession(
                cameras, robot_client, args.instruction,
                lambda obs: infer(http, inference_url, obs, inference_timeout),
                camera_cfg=camera_cfg, robot_cfg=robot, require_live=physical_motion, processor=processor,
            )

        if args.closed_loop:
            run_closed_loop(args, status, robot, robot_client, new_task, window_steps)
            return
        task = new_task()
        gripper_rejected = 0
        rejected = 0
        for _ in range(args.steps):
            print("VLA client: capturing observation and requesting RTX inference", flush=True)
            started, obs, _, reply = task.request()
            print("VLA client: RTX inference complete", flush=True)
            if standard or reply.get("model_mode") == "standard-rdt-1b":
                if not standard:
                    raise ValueError("unexpected standard RDT response")
                if args.trace_jsonl:
                    with open(args.trace_jsonl, "a", encoding="utf-8") as out:
                        out.write(json.dumps(dict(id=obs["id"], task_id=task.task_id,
                            observed_q=obs["q"], reply=reply), allow_nan=False) + "\n")
                actions = standard_actions(reply, obs["id"], task.task_id)
                print("standard-rdt-1b", obs["id"], "H64x8 first_delta", actions[0][:7],
                      "first_grip", actions[0][7], "executed", False, flush=True)
                continue
            fresh_state = robot_client.state()
            tolerance = float(robot["expected_state_tolerance_rad"])
            if any(abs(float(a) - float(b)) > tolerance
                    for a, b in zip(obs["q"], fresh_state["q"])):
                 raise ValueError("robot state changed during inference")
            if args.vla_single_step:
                actions = reply.get("actions")
                if reply.get("id") != obs["id"] or not isinstance(actions, list) or not actions:
                    raise ValueError("invalid VLA single-step response")
                first = actions[0]
                if not isinstance(first, list) or len(first) not in (7, 8):
                    raise ValueError("invalid VLA single-step action")
                limit = float(robot["hardware_trajectory_max_delta_rad"])
                max_delta = max((abs(float(value)), index + 1, float(value))
                                for index, value in enumerate(first[:7]))
                if max_delta[0] > limit:
                    raise ValueError(
                        f"VLA first step exceeds hardware trajectory limit: "
                        f"J{max_delta[1]}={max_delta[2]:.6f} rad, limit={limit:.6f} rad"
                    )
                interval = reply.get("action_interval_s", robot["model_action_interval_s"])
                print("VLA single-step proposed delta", first, "max", max_delta,
                      "planned_from_state", fresh_state["state_id"], flush=True)
                if not args.motion:
                    plan = robot_client.validate_chunk(
                        [first], interval, fresh_state["q"], fresh_state["state_id"])
                    print(status["mode"], obs["id"], "chunk_steps", 1,
                          "planned_duration_s", plan["duration_s"], "executed", False,
                          flush=True)
                    continue
                print("WARNING: This requests PHYSICAL MOTION for one VLA action.")
                try:
                    confirmation = input("Type EXECUTE exactly to continue: ").strip()
                except (EOFError, KeyboardInterrupt):
                    confirmation = ""
                if confirmation != "EXECUTE":
                    print("Cancelled: no trajectory action was sent.", flush=True)
                    continue
                current = robot_client.state()
                mode = robot_client.status()
                if mode.get("mode") != "hardware" or not mode.get("motion_enabled"):
                    raise ValueError("hardware motion permission changed after confirmation")
                if any(abs(float(a) - float(b)) > tolerance
                       for a, b in zip(fresh_state["q"], current["q"])):
                    raise ValueError("robot state changed after VLA plan confirmation")
                plan = robot_client.validate_chunk(
                    [first], interval, current["q"], current["state_id"])
                result = robot_client.execute_chunk(
                    [first], interval, current["q"], current["state_id"], plan["command_id"])
                print(status["mode"], obs["id"], "first_delta", first,
                      "planned_duration_s", plan["duration_s"],
                      "executed", result.get("executed", False), flush=True)
                continue
            if args.vla_chunk:
                print("VLA client: validating full chunk", flush=True)
                actions = reply.get("actions")
                if reply.get("id") != obs["id"] or not isinstance(actions, list) or not actions:
                    raise ValueError("invalid VLA chunk response")
                if reply.get("horizon") == 64:
                    actions = native_h64_actions(reply)
                interval = reply.get("action_interval_s", robot["model_action_interval_s"])
                committed_actions = actions
                if window_steps is not None:
                    committed_actions = actions[:window_steps]
                plan = robot_client.validate_chunk(
                    committed_actions, interval, fresh_state["q"], fresh_state["state_id"])
                effective_steps = len(committed_actions)
                committed_actions = actions[:effective_steps]
                print("VLA chunk", obs["id"], "steps", len(actions),
                      "window_steps", len(committed_actions),
                      "planned_duration_s", plan["duration_s"],
                      "target_q", plan["target_q"], "max_delta",
                      max(abs(float(value)) for action in actions for value in action),
                      flush=True)
                if not args.motion:
                    print(status["mode"], obs["id"], "chunk_steps", len(committed_actions),
                          "planned_duration_s", plan["duration_s"], "executed", False,
                          flush=True)
                    continue
                print("WARNING: This requests PHYSICAL MOTION for one full VLA chunk.")
                try:
                    confirmation = input("Type EXECUTE exactly to continue: ").strip()
                except (EOFError, KeyboardInterrupt):
                    confirmation = ""
                if confirmation != "EXECUTE":
                    print("Cancelled: no VLA chunk was sent.", flush=True)
                    continue
                current = robot_client.state()
                mode = robot_client.status()
                if mode.get("mode") != "hardware" or not mode.get("motion_enabled"):
                    raise ValueError("hardware motion permission changed after confirmation")
                if any(abs(float(a) - float(b)) > tolerance
                       for a, b in zip(fresh_state["q"], current["q"])):
                    raise ValueError("robot state changed after VLA chunk confirmation")
                current_plan = robot_client.validate_chunk(
                    committed_actions, interval, current["q"], current["state_id"])
                result = robot_client.execute_chunk(
                    committed_actions, interval, current["q"], current["state_id"],
                    current_plan["command_id"])
                print(status["mode"], obs["id"], "chunk_steps", len(actions),
                      "planned_duration_s", current_plan["duration_s"],
                      "executed", result.get("executed", False), flush=True)
                continue
            if args.dry_run and reply.get("action_interval_s"):
                actions = reply.get("actions")
                if reply.get("id") != obs["id"] or not isinstance(actions, list) or not actions:
                    raise ValueError("invalid trajectory response")
                if args.trace_jsonl:
                    trace = dict(id=obs["id"], task_id=task.task_id, observed_q=obs["q"],
                                 has_history=obs["image_history"][0] is not None,
                                 state=fresh_state, reply=reply, robot_config=robot)
                    with open(args.trace_jsonl, "a", encoding="utf-8") as out:
                        out.write(json.dumps(trace, allow_nan=False) + "\n")
                if reply.get("model_mode") == "pickcube":
                    actions = _pickcube_preview_actions(actions)
                try:
                    plan = _preview_chunk(robot_client, actions, reply["action_interval_s"],
                                          fresh_state, robot, obs["q"])
                except InvalidGripperPrediction as exc:
                    if not args.trace_jsonl or reply.get("model_mode") != "pickcube":
                        raise
                    gripper_rejected += 1
                    print(f"{obs['id']} history={trace['has_history']} {exc}. "
                          "Raw prediction saved; no validation request sent.", flush=True)
                    continue
                except TimingRejected as exc:
                    if not args.trace_jsonl:
                        raise
                    rejected += 1
                    print(f"{obs['id']} history={trace['has_history']} {exc}", flush=True)
                    continue
                print(status["mode"], obs["id"], "chunk_steps", len(actions),
                      "planned_duration_s", plan["duration_s"], "executed", False,
                      flush=True)
                continue
            buffer = ActionBuffer(reply, obs["id"], started, robot)
            delta = buffer.pop()
            duration = float(robot["trajectory_duration_s"])
            dry_run = args.dry_run or status["mode"] in ("dry-run", "read-only")
            dry_run = dry_run or (status["mode"] == "hardware" and not args.motion)
            if dry_run:
                result = robot_client.validate(
                    delta, duration, obs["q"], obs["robot_state_id"]
                )
            else:
                validation = robot_client.validate(
                    delta, duration, obs["q"], obs["robot_state_id"]
                )
                result = robot_client.execute(
                    delta, duration, obs["q"], obs["robot_state_id"],
                    validation["command_id"],
                )
            print(status["mode"], obs["id"], "q", obs["q"], "delta", delta,
                  "duration_s", duration, "executed", result.get("executed", False),
                  flush=True)
        if rejected or gripper_rejected:
            raise SystemExit(f"Dry-run timing rejected {rejected}/{args.steps}, "
                             f"gripper rejected {gripper_rejected}/{args.steps}. Trace: {args.trace_jsonl}")


if __name__ == "__main__":
    main()
