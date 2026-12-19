import argparse
from collections import deque
from contextlib import closing
import json
import subprocess
from urllib.request import Request, build_opener, ProxyHandler

from common import ROOT, config, joints
from .action_buffer import ActionBuffer
from .camera_capture import Cameras
from .observation_manager import observe


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--cameras", action="store_true")
    parser.add_argument("--hardware", action="store_true")
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--instruction", default="Hold position")
    args = parser.parse_args()
    if args.hardware and not args.cameras:
        parser.error("hardware requires --cameras")
    net, robot = config("network"), config("robot")
    host = "127.0.0.1" if args.local else net["server_ip"]
    url = f"http://{host}:{net['port']}/infer"
    http = build_opener(ProxyHandler({}))
    mode = "hardware" if args.hardware else "sim"
    image_history = deque(maxlen=2)
    command = [ROOT / "build/franka_controller", mode, robot["robot_ip"],
               str(robot["step_s"]), str(robot["max_delta_rad"])]
    for suffix in ("_min", "_max"):
        command.extend(map(str, joints(robot[mode + suffix])))
    with closing(Cameras(config("camera"), args.cameras)) as cameras, subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as controller:
        for _ in range(args.steps):
            started, obs = observe(
                cameras, controller, args.instruction,
                gripper_position_m=robot.get("gripper_position_m"),
            )
            image_history.append(obs["images"])
            if len(image_history) == 1:
                obs["image_history"] = [obs["images"], obs["images"]]
            else:
                obs["image_history"] = list(image_history)
            request = Request(url, json.dumps(obs).encode(), {"Content-Type": "application/json"})
            with http.open(request, timeout=net["timeout_s"]) as response:
                reply = json.loads(response.read(65536))
            buffer = ActionBuffer(reply, obs["id"], started, robot)
            delta = buffer.pop()  # Replan after the first action.
            controller.stdin.write("move " + " ".join(map(str, delta)) + "\n")
            controller.stdin.flush()
            if controller.stdout.readline().strip() != "done":
                raise RuntimeError("controller failed")
            print(mode, obs["id"], "q", obs["q"], "delta", delta, flush=True)


if __name__ == "__main__":
    main()
