"""End-to-end RTX-to-Panda2018 single-action test with synthetic cameras."""

import argparse
from contextlib import closing
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, build_opener
import uuid

from common import config, joints
from .action_buffer import ActionBuffer
from .camera_capture import Cameras
from .robot_client import RobotClient, RobotClientError
from .vla_client import infer
from robot.motion_test import (
    MotionTestError,
    run_action_test,
    status_and_state,
)
from robot.robot_server import SafetyError


def request_mock_action(robot, camera_cfg, robot_cfg, *, instruction, vla_url,
                        timeout_s):
    status, state, q = status_and_state(robot, robot_cfg)
    with closing(Cameras(camera_cfg, False)) as cameras:
        started = time.monotonic()
        images = cameras.capture()
    observation = {
        "id": uuid.uuid4().hex,
        "instruction": instruction,
        "images": images,
        "q": q,
        "robot_state_id": state["state_id"],
        "camera_metadata": cameras.last_capture_metadata,
        "image_history": [images, images],
        "gripper_position_m": state.get("gripper_position_m"),
    }
    if observation["gripper_position_m"] is None:
        raise MotionTestError("robot state is missing measured gripper_position_m")
    reply = infer(
        build_opener(ProxyHandler({})), vla_url, observation, timeout_s
    )
    if reply.get("model_mode") != "mock":
        raise MotionTestError(
            f"RTX server is not in mock mode: {reply.get('model_mode')!r}"
        )
    action = ActionBuffer(reply, observation["id"], started, robot_cfg).pop()
    print(f"RTX request: {observation['id']}")
    print(f"RTX model mode: {reply['model_mode']}")
    print(f"Robot mode at observation: {status['mode']}")
    print("Observed q (rad): " + " ".join(f"{value:+.6f}" for value in q))
    print("Received action (rad): " + " ".join(f"{value:+.6f}" for value in action))
    print(f"Action interval metadata: {reply.get('action_interval_s')}")
    return joints(action)


def main():
    net, robot_cfg = config("network"), config("robot")
    parser = argparse.ArgumentParser(
        description="RTX-to-Panda2018 single synthetic-observation action test"
    )
    parser.add_argument("--vla-host", default=net["server_ip"])
    parser.add_argument("--vla-port", type=int, default=net["port"])
    parser.add_argument("--robot-host", default=net["robot_server_ip"],
                        help="Panda2018 host; use 127.0.0.1 with SSH port forwarding")
    parser.add_argument("--robot-port", type=int,
                        default=net["robot_server_port"])
    parser.add_argument("--duration", type=float,
                        default=float(robot_cfg["trajectory_duration_s"]))
    parser.add_argument("--instruction", default="Hold position")
    parser.add_argument("--execute", action="store_true",
                        help="after validation, require operator confirmation and motion")
    args = parser.parse_args()

    robot = RobotClient(
        args.robot_host, args.robot_port,
        max(float(net["robot_timeout_s"]), args.duration + 1.0),
    )
    vla_url = f"http://{args.vla_host}:{args.vla_port}/infer"
    try:
        action = request_mock_action(
            robot, config("camera"), robot_cfg,
            instruction=args.instruction, vla_url=vla_url,
            timeout_s=float(net["timeout_s"]),
        )
        result = run_action_test(
            robot, robot_cfg, action=action, duration=args.duration,
            execute=args.execute,
        )
        if result["executed"]:
            displacement = [after - before for before, after in
                            zip(result["before_q"], result["after_q"])]
            print("Actual joint displacement (rad): " +
                  " ".join(f"{value:+.6f}" for value in displacement))
        else:
            print("No physical action was executed.")
    except (MotionTestError, SafetyError, RobotClientError, ValueError,
            HTTPError, URLError, TimeoutError) as exc:
        parser.exit(2, f"action test aborted safely: {exc}\n")


if __name__ == "__main__":
    main()
