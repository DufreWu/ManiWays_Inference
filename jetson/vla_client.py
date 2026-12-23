import argparse
from collections import deque
from contextlib import closing
import json
import math
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener, ProxyHandler

from common import config, ROOT
import yaml

from .action_buffer import ActionBuffer
from .camera_capture import Cameras
from .closed_loop import ClosedLoopSimulatorRunner, HardwareClosedLoopRunner
from .observation_manager import observe
from .robot_client import RobotClient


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
        raise RuntimeError(f"inference request failed after {timeout_s:.1f}s: {exc}") from exc


def _inference_timeout(http, inference_url, default):
    status_url = inference_url.rsplit("/infer", 1)[0] + "/status"
    try:
        with http.open(Request(status_url), timeout=0.5) as response:
            payload = json.loads(response.read(65536))
        if payload.get("model_mode") != "standard-rdt-1b":
            return float(config("model").get("inference", {}).get("http_timeout_s", default))
        cfg = yaml.safe_load((ROOT / "config" / "model_standard_rdt.yaml").read_text())
        return float(cfg.get("inference", {}).get("http_timeout_s", 120.0))
    except Exception:
        return float(config("model").get("inference", {}).get("http_timeout_s", default))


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
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--instruction", default="Hold position")
    args = parser.parse_args()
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
    inference_timeout = _inference_timeout(http, inference_url, net["timeout_s"])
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
    if status["mode"] == "hardware" and not args.motion:
        print("hardware server detected; actions will be validated only", flush=True)
    image_history = deque(maxlen=2)

    print("VLA client: opening cameras", flush=True)
    with closing(Cameras(config("camera"), args.cameras)) as cameras:
        print("VLA client: cameras ready", flush=True)
        for _ in range(args.steps):
            print("VLA client: capturing observation", flush=True)
            started, obs = observe(
                cameras, robot_client, args.instruction,
                gripper_position_m=robot.get("gripper_position_m"),
            )
            image_history.append(obs["images"])
            obs["image_history"] = ([obs["images"], obs["images"]]
                                      if len(image_history) == 1
                                      else list(image_history))
            print("VLA client: requesting RTX inference", flush=True)
            reply = infer(http, inference_url, obs, inference_timeout)
            print("VLA client: RTX inference complete", flush=True)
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
                if not isinstance(first, list) or len(first) != 7:
                    raise ValueError("invalid VLA single-step action")
                limit = float(robot["hardware_trajectory_max_delta_rad"])
                max_delta = max((abs(float(value)), index + 1, float(value))
                                for index, value in enumerate(first))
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
                interval = reply.get("action_interval_s", robot["model_action_interval_s"])
                if args.closed_loop:
                    first_reply = reply
                    planned_endpoint = list(fresh_state["q"])

                    def infer_next_window():
                        nonlocal first_reply
                        if first_reply is not None:
                            result = first_reply
                            first_reply = None
                            return result
                        print("VLA client: capturing prefetch observation", flush=True)
                        _, next_obs = observe(
                            cameras, robot_client, args.instruction,
                            gripper_position_m=robot.get("gripper_position_m"),
                        )
                        next_obs["q"] = list(planned_endpoint)
                        image_history.append(next_obs["images"])
                        next_obs["image_history"] = (
                            [next_obs["images"], next_obs["images"]]
                            if len(image_history) == 1 else list(image_history)
                        )
                        return infer(http, inference_url, next_obs, inference_timeout)

                    def append_window(window):
                        nonlocal planned_endpoint
                        queued = robot_client.queue_chunk(
                            window.actions, window.interval_s, planned_endpoint
                        )
                        planned_endpoint = list(queued["target_q"])
                        print("VLA closed-loop queued", window.request_id,
                              "steps", len(window.actions), "depth", queued["depth"],
                              "target_q", planned_endpoint, flush=True)

                    def consume_window(window):
                        for _segment in window.actions:
                            robot_client.next_queued_segment()
                        print("VLA closed-loop consumed", window.request_id,
                              "steps", len(window.actions), flush=True)

                    effective_steps = window_steps or int(
                        robot.get("closed_loop_execution_window_steps", 20)
                    )
                    if args.hardware_closed_loop:
                        print("WARNING: This requests PHYSICAL CLOSED-LOOP MOTION.")
                        try:
                            confirmation = input("Type EXECUTE exactly to continue: ").strip()
                        except (EOFError, KeyboardInterrupt):
                            confirmation = ""
                        if confirmation != "EXECUTE":
                            print("Cancelled: no hardware closed-loop window was sent.", flush=True)
                            return
                        current = robot_client.state()
                        mode = robot_client.status()
                        if mode.get("mode") != "hardware" or not mode.get("motion_enabled"):
                            raise ValueError("hardware motion permission changed after confirmation")
                        if any(abs(float(a) - float(b)) > tolerance
                               for a, b in zip(fresh_state["q"], current["q"])):
                            raise ValueError("robot state changed after closed-loop confirmation")
                        with HardwareClosedLoopRunner(
                            infer_next_window, append_window, robot_client.closed_loop_status,
                            current["q"], effective_steps, args.steps,
                        ) as runner:
                            completed = runner.run()
                    else:
                        with ClosedLoopSimulatorRunner(
                            infer_next_window, append_window, consume_window,
                            fresh_state["q"], effective_steps, args.steps,
                        ) as runner:
                            completed = runner.run()
                    final_state = robot_client.state()
                    if any(abs(float(a) - float(b)) > tolerance
                           for a, b in zip(final_state["q"], planned_endpoint)):
                        raise ValueError("simulator endpoint differs from closed-loop plan")
                    print(status["mode"], obs["id"], "closed_loop_windows", completed,
                          "window_steps", effective_steps,
                          "final_q", final_state["q"], "executed", True, flush=True)
                    return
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
            if reply.get("model_mode") == "standard-rdt-1b":
                if not args.dry_run:
                    raise ValueError("standard RDT benchmark requires --dry-run")
                actions = reply.get("actions")
                if reply.get("id") != obs["id"] or not isinstance(actions, list) or not actions:
                    raise ValueError("invalid standard RDT benchmark response")
                first = actions[0]
                if not isinstance(first, list) or len(first) != 7:
                    raise ValueError("invalid standard RDT benchmark action")
                plan = robot_client.validate_chunk(
                    actions, reply.get("action_interval_s", robot["model_action_interval_s"]),
                    fresh_state["q"], fresh_state["state_id"],
                )
                max_delta = max((abs(float(value)), index + 1, float(value))
                                for index, value in enumerate(first))
                print("standard-rdt-1b", obs["id"], "q", obs["q"], "first_delta", first,
                      "max_delta", max_delta, "planned_duration_s", plan["duration_s"],
                      "executed", False, flush=True)
                continue
            if args.dry_run and reply.get("action_interval_s"):
                actions = reply.get("actions")
                if reply.get("id") != obs["id"] or not isinstance(actions, list) or not actions:
                    raise ValueError("invalid trajectory response")
                plan = robot_client.validate_chunk(
                    actions, reply["action_interval_s"], fresh_state["q"], fresh_state["state_id"],
                )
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


if __name__ == "__main__":
    main()
