"""Standalone, operator-controlled single-joint test for the Panda2018 service."""

import argparse
import math
import time

from common import config, joints
from jetson.robot_client import RobotClient, RobotClientError
from robot.robot_server import SafetyError, validate_limits


class MotionTestError(RuntimeError):
    pass


def fresh_state(client, max_age_s):
    requested_at = time.monotonic()
    state = client.state()
    received_at = time.monotonic()
    q = joints(state["q"])
    elapsed = received_at - requested_at
    if not math.isfinite(float(state.get("timestamp"))):
        raise MotionTestError("robot state timestamp is invalid")
    if elapsed > max_age_s:
        raise MotionTestError(
            f"robot state request exceeded max_age_s: {elapsed:.3f} s"
        )
    return state, q


def status_and_state(client, cfg):
    status = client.status()
    state, q = fresh_state(client, float(cfg["max_age_s"]))
    if status.get("mode") != state.get("mode"):
        raise MotionTestError("robot status and state report different modes")
    mode = status["mode"]
    if mode in ("read-only", "hardware") and status.get("controller_status") != "running":
        raise MotionTestError("libfranka controller is not running")
    if not isinstance(state.get("state_id"), str) or not state["state_id"]:
        raise MotionTestError("robot state is missing state_id")
    return status, state, q


def print_plan(q, target, action, joint, duration, mode):
    joint_index = joint - 1
    print(f"Robot mode: {mode}")
    print(f"Trajectory duration: {duration:.3f} s")
    print("Current joints (rad):")
    print(" ".join(f"J{i + 1}={value:+.6f}" for i, value in enumerate(q)))
    print("Action (rad):")
    print(" ".join(f"J{i + 1}={value:+.6f}" for i, value in enumerate(action)))
    print("Proposed target (rad):")
    print(" ".join(f"J{i + 1}={value:+.6f}" for i, value in enumerate(target)))
    print(
        f"J{joint}: {q[joint_index]:+.6f} -> {target[joint_index]:+.6f} "
        f"({action[joint_index]:+.6f} rad)"
    )


def print_comparison(before, expected, after):
    tolerance = max(abs(actual - wanted) for actual, wanted in zip(after, expected))
    print("Before / expected / after / error (rad):")
    for index, (start, wanted, actual) in enumerate(zip(before, expected, after), 1):
        print(
            f"J{index}: {start:+.6f} / {wanted:+.6f} / {actual:+.6f} / "
            f"{actual - wanted:+.6f}"
        )
    return tolerance


def run_action_test(client, cfg, *, action, duration, execute):
    status, state, q = status_and_state(client, cfg)
    mode = status["mode"]
    action = joints(action)
    moving = [index for index, value in enumerate(action) if value != 0]
    if not moving:
        raise MotionTestError("action has no non-zero joint displacement")
    joint = moving[0] + 1
    displacement = action[moving[0]]
    hardware = mode in ("read-only", "hardware")
    # The local calculation is a proposal. The server's target is authoritative
    # and must be calculated from the exact state_id returned by GET /state.
    proposal = validate_limits(q, action, duration, cfg, hardware=hardware)
    validated = client.validate(action, duration, q, state["state_id"])
    if not validated.get("valid"):
        raise MotionTestError("robot server rejected the proposed action")
    if validated.get("state_id") != state["state_id"]:
        raise MotionTestError("robot server validated a different state snapshot")
    authoritative_q = joints(validated.get("state_q"))
    target = joints(validated.get("target_q"))
    tolerance = float(cfg["expected_state_tolerance_rad"])
    if any(abs(a - b) > tolerance for a, b in zip(q, authoritative_q)):
        raise MotionTestError("state snapshot returned by validation changed unexpectedly")
    expected_target = [value + delta for value, delta in zip(authoritative_q, action)]
    if any(abs(a - b) > 1e-12 for a, b in zip(target, expected_target)):
        raise MotionTestError("robot server target is inconsistent with its state snapshot")
    if any(abs(a - b) > tolerance for a, b in zip(proposal, target)):
        raise MotionTestError("proposal differs from authoritative validated target")

    print_plan(q, target, action, joint, duration, mode)
    if not execute:
        print(f"Motion permission reported by server: {bool(status.get('motion_enabled'))}")
        print("Dry-run only: no action was sent to /action and no motion occurred.")
        return {"executed": False, "before_q": q, "target_q": target,
                "after_q": None, "mode": mode}

    if mode in ("read-only", "dry-run"):
        raise MotionTestError(f"server mode {mode!r} cannot execute motion")
    if mode == "hardware":
        if not status.get("motion_enabled") or not state.get("motion_enabled"):
            raise MotionTestError("physical motion is not enabled on Panda2018")
    elif mode != "mock":
        raise MotionTestError(f"unsupported robot mode {mode!r}")

    warning = ("PHYSICAL MOTION" if mode == "hardware" else "mock state update")
    print(f"\nWARNING: --execute requests {warning} on J{joint} by {displacement:+.6f} rad.")
    print("Verify the workspace, brakes, collision conditions, and operator position.")
    try:
        confirmation = input("Type EXECUTE exactly to continue: ").strip()
    except (EOFError, KeyboardInterrupt):
        confirmation = ""
    if confirmation != "EXECUTE":
        print("Cancelled: no /action request was sent.")
        return {"executed": False, "cancelled": True, "before_q": q,
                "target_q": target, "after_q": None, "mode": mode}

    # Confirmation approves the displacement, not a stale absolute target.
    # Re-read mode, permission, freshness and one new state snapshot now, then
    # validate the action from that exact snapshot before the /action request.
    status_before, state_before, command_q = status_and_state(client, cfg)
    if status_before.get("mode") != mode:
        raise MotionTestError("robot mode changed after operator confirmation")
    if mode == "hardware" and not (
        status_before.get("motion_enabled") and state_before.get("motion_enabled")
    ):
        raise MotionTestError("physical motion permission changed after operator confirmation")
    current_validation = client.validate(
        action, duration, command_q, state_before["state_id"]
    )
    if not current_validation.get("valid"):
        raise MotionTestError("robot server rejected the post-confirmation action")
    if current_validation.get("state_id") != state_before["state_id"]:
        raise MotionTestError("robot server validated a different post-confirmation state")
    validated_q = joints(current_validation.get("state_q"))
    current_target = joints(current_validation.get("target_q"))
    if any(abs(a - b) > 1e-12 for a, b in
           zip(current_target, [value + delta for value, delta in zip(validated_q, action)])):
        raise MotionTestError("post-confirmation target is inconsistent with state snapshot")
    print("\nPost-confirmation authoritative target:")
    print_plan(validated_q, current_target, action, joint, duration, mode)

    result = client.execute(
        action, duration, command_q, state_before["state_id"],
        current_validation["command_id"],
    )
    if not result.get("executed"):
        raise MotionTestError("robot server did not execute the validated action")

    _, _, after_q = status_and_state(client, cfg)
    expected_after = current_target
    error = print_comparison(command_q, expected_after, after_q)
    tolerance = float(cfg["expected_state_tolerance_rad"])
    if error > tolerance:
        raise MotionTestError(
            f"post-motion position mismatch {error:.6f} rad exceeds {tolerance:.6f} rad"
        )
    print(f"Post-motion verification passed (maximum error {error:.6f} rad).")
    return {"executed": True, "before_q": command_q,
            "target_q": expected_after, "after_q": after_q, "mode": mode}


def run_motion_test(client, cfg, *, joint, displacement, duration, execute):
    if not 1 <= joint <= 7:
        raise MotionTestError("joint must be between 1 and 7")
    if not math.isfinite(displacement) or displacement == 0:
        raise MotionTestError("displacement must be a finite non-zero value")
    action = [0.0] * 7
    action[joint - 1] = displacement
    return run_action_test(client, cfg, action=action, duration=duration,
                           execute=execute)


def main():
    net, robot = config("network"), config("robot")
    parser = argparse.ArgumentParser(
        description="Standalone single-joint Panda2018 motion test; dry-run by default"
    )
    parser.add_argument("--host", default=net["robot_server_ip"])
    parser.add_argument("--port", type=int, default=net["robot_server_port"])
    parser.add_argument("--local", action="store_true",
                        help="connect to a robot server on 127.0.0.1")
    parser.add_argument("--joint", type=int, default=1, metavar="1-7")
    parser.add_argument("--displacement", type=float, default=0.001, metavar="RAD")
    parser.add_argument("--duration", type=float,
                        default=float(robot["trajectory_duration_s"]), metavar="SECONDS")
    parser.add_argument("--execute", action="store_true",
                        help="after validation, ask the operator to explicitly confirm motion")
    args = parser.parse_args()

    host = "127.0.0.1" if args.local else args.host
    client = RobotClient(
        host, args.port,
        max(float(net["robot_timeout_s"]), args.duration + 1.0)
    )
    try:
        run_motion_test(
            client, robot, joint=args.joint, displacement=args.displacement,
            duration=args.duration, execute=args.execute,
        )
    except (MotionTestError, SafetyError, RobotClientError, ValueError) as exc:
        parser.exit(2, f"motion test aborted safely: {exc}\n")


if __name__ == "__main__":
    main()
