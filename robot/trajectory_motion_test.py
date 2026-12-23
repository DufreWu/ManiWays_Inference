"""Operator-controlled one-segment hardware trajectory motion test."""

import argparse
import math

from common import config
from jetson.robot_client import RobotClient, RobotClientError
from .motion_test import MotionTestError, print_comparison, print_plan, status_and_state
from .robot_server import SafetyError


def run_trajectory_test(client, cfg, *, joint, displacement, execute):
    if not 1 <= joint <= 7:
        raise MotionTestError("joint must be between 1 and 7")
    if not math.isfinite(displacement) or displacement == 0:
        raise MotionTestError("displacement must be a finite non-zero value")
    if abs(displacement) > float(cfg["hardware_trajectory_max_delta_rad"]):
        raise MotionTestError("single-segment displacement exceeds hardware trajectory limit")

    action = [0.0] * 7
    action[joint - 1] = displacement
    actions = [action]
    interval = float(cfg["model_action_interval_s"])
    status, state, q = status_and_state(client, cfg)
    mode = status["mode"]
    if mode != "hardware":
        raise MotionTestError("single-segment trajectory hardware test requires hardware mode")
    if not status.get("motion_enabled") or not state.get("motion_enabled"):
        raise MotionTestError("physical motion is not enabled on Panda2018")

    plan = client.validate_chunk(actions, interval, q, state["state_id"])
    target = plan.get("target_q")
    duration = float(plan.get("duration_s", 0.0))
    if not plan.get("valid") or not isinstance(target, list) or len(target) != 7 or duration <= 0:
        raise MotionTestError("robot server rejected the single-segment trajectory")
    print_plan(q, target, action, joint, duration, mode)
    print(f"Planned velocity/acceleration caps: {cfg['hardware_trajectory_max_velocity_rad_s']} / "
          f"{cfg['hardware_trajectory_max_acceleration_rad_s2']}")
    if not execute:
        print("Dry-run only: no trajectory execution request was sent.")
        return {"executed": False, "before_q": q, "target_q": target, "after_q": None}

    print("\nWARNING: This requests PHYSICAL MOTION.")
    print("Clear the workspace and keep the emergency stop immediately available.")
    try:
        confirmation = input("Type EXECUTE exactly to continue: ").strip()
    except (EOFError, KeyboardInterrupt):
        confirmation = ""
    if confirmation != "EXECUTE":
        print("Cancelled: no trajectory execution request was sent.")
        return {"executed": False, "cancelled": True, "before_q": q,
                "target_q": target, "after_q": None}

    status_now, state_now, command_q = status_and_state(client, cfg)
    if status_now.get("mode") != "hardware" or not (
        status_now.get("motion_enabled") and state_now.get("motion_enabled")
    ):
        raise MotionTestError("hardware motion permission changed after confirmation")
    current = client.validate_chunk(actions, interval, command_q, state_now["state_id"])
    if not current.get("valid") or current.get("state_id") != state_now["state_id"]:
        raise MotionTestError("robot server rejected the post-confirmation trajectory")
    current_target = current["target_q"]
    print("\nPost-confirmation authoritative plan:")
    print_plan(command_q, current_target, action, joint, float(current["duration_s"]), mode)

    result = client.execute_chunk(
        actions, interval, command_q, state_now["state_id"], current["command_id"]
    )
    if not result.get("executed"):
        raise MotionTestError("robot server did not execute the validated trajectory")
    _, _, after_q = status_and_state(client, cfg)
    error = print_comparison(command_q, current_target, after_q)
    tolerance = float(cfg["expected_state_tolerance_rad"])
    if error > tolerance:
        raise MotionTestError(
            f"post-motion position mismatch {error:.6f} rad exceeds {tolerance:.6f} rad"
        )
    print(f"Post-motion verification passed (maximum error {error:.6f} rad).")
    return {"executed": True, "before_q": command_q,
            "target_q": current_target, "after_q": after_q}


def main():
    net, cfg = config("network"), config("robot")
    parser = argparse.ArgumentParser(
        description="One-segment Panda2018 hardware trajectory test"
    )
    parser.add_argument("--host", default=net["robot_server_ip"])
    parser.add_argument("--port", type=int, default=net["robot_server_port"])
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--joint", type=int, default=1)
    parser.add_argument("--displacement", type=float, default=0.001)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    client = RobotClient(
        "127.0.0.1" if args.local else args.host,
        args.port,
        max(float(net["robot_timeout_s"]), float(cfg["trajectory_duration_max_s"]) + 1.0),
    )
    try:
        run_trajectory_test(
            client, cfg, joint=args.joint,
            displacement=args.displacement, execute=args.execute,
        )
    except (MotionTestError, SafetyError, RobotClientError, ValueError) as exc:
        parser.exit(2, f"trajectory test aborted safely: {exc}\n")


if __name__ == "__main__":
    main()
