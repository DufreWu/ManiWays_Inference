import argparse
from collections import deque
from contextlib import closing
import json
from urllib.request import Request, build_opener, ProxyHandler

from common import config
from .action_buffer import ActionBuffer
from .camera_capture import Cameras
from .observation_manager import observe
from .robot_client import RobotClient


def infer(http, url, observation, timeout_s):
    request = Request(url, json.dumps(observation).encode(),
                      {"Content-Type": "application/json"})
    with http.open(request, timeout=timeout_s) as response:
        return json.loads(response.read(65536))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true",
                        help="use localhost for both inference and robot servers")
    parser.add_argument("--cameras", action="store_true")
    parser.add_argument("--hardware", action="store_true",
                        help="require the robot server to be in hardware mode")
    parser.add_argument("--motion", action="store_true",
                        help="permit execution when the remote robot server is in hardware mode")
    parser.add_argument("--dry-run", action="store_true",
                        help="validate actions without executing them")
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--instruction", default="Hold position")
    args = parser.parse_args()
    if args.hardware and not args.cameras:
        parser.error("hardware requires --cameras")
    if args.motion and args.dry_run:
        parser.error("--motion and --dry-run cannot be combined")
    if args.steps < 1:
        parser.error("steps must be positive")

    net, robot = config("network"), config("robot")
    inference_host = "127.0.0.1" if args.local else net["server_ip"]
    robot_host = "127.0.0.1" if args.local else net["robot_server_ip"]
    inference_url = f"http://{inference_host}:{net['port']}/infer"
    http = build_opener(ProxyHandler({}))
    robot_client = RobotClient(robot_host, net["robot_server_port"],
                               min(float(net["timeout_s"]),
                                   float(net["robot_timeout_s"])))
    status = robot_client.status()
    if args.hardware and status["mode"] != "hardware":
        parser.error(f"hardware requested but robot server mode is {status['mode']!r}")
    if status["mode"] == "hardware" and not args.motion:
        print("hardware server detected; actions will be validated only", flush=True)
    image_history = deque(maxlen=2)

    with closing(Cameras(config("camera"), args.cameras)) as cameras:
        for _ in range(args.steps):
            started, obs = observe(
                cameras, robot_client, args.instruction,
                gripper_position_m=robot.get("gripper_position_m"),
            )
            image_history.append(obs["images"])
            obs["image_history"] = ([obs["images"], obs["images"]]
                                      if len(image_history) == 1
                                      else list(image_history))
            reply = infer(http, inference_url, obs, net["timeout_s"])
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
