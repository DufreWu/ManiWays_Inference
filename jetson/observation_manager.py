import time
import uuid

from common import joints


CAPTURE_ATTEMPTS = 3


def require_live_cameras(metadata, camera_cfg, max_age_s):
    """Reject synthetic, foreign or outdated frames before they can cause motion."""
    now_ns = time.time_ns()
    for name, expected in camera_cfg["serial_numbers"].items():
        camera = (metadata or {}).get(name) or {}
        if camera.get("serial_number") != int(expected):
            raise ValueError(
                f"hardware motion requires the live {name} camera {expected}, "
                f"got serial {camera.get('serial_number')!r}"
            )
        age_s = (now_ns - int(camera["timestamp_ns"])) / 1e9
        if not -0.05 <= age_s <= max_age_s:
            raise ValueError(f"{name} camera frame is stale: age={age_s:.3f} s")


def capture_pair(cameras, interval_s, tolerance_s, *, sleep=time.sleep, clock=time.monotonic):
    """Capture frames one control interval apart, as the model saw them in training."""
    spacing = {}
    for _ in range(CAPTURE_ATTEMPTS):
        started = clock()
        previous = cameras.capture()
        previous_metadata = cameras.last_capture_metadata
        sleep(max(0.0, interval_s - (clock() - started)))
        current = cameras.capture()
        metadata = cameras.last_capture_metadata
        spacing = {
            name: (metadata[name]["timestamp_ns"] - previous_metadata[name]["timestamp_ns"]) / 1e9
            for name in metadata
        }
        if all(abs(value - interval_s) <= tolerance_s for value in spacing.values()):
            return previous, current, metadata
    raise RuntimeError(
        f"camera frames are not one control interval ({interval_s:.3f} s) apart: {spacing}"
    )


def observe(cameras, robot, instruction, *, interval_s=None, tolerance_s=None):
    """Build an observation from the measured robot state.

    Without interval_s this is the first observation of a task and the history is
    explicitly missing; the policy then uses its training-time background frame.
    """
    if interval_s is None:
        started = time.monotonic()
        previous, images = None, cameras.capture()
        metadata = cameras.last_capture_metadata
    else:
        previous, images, metadata = capture_pair(cameras, interval_s, tolerance_s)
        started = time.monotonic()
    state = robot.state()
    q = joints(state["q"])
    measured_gripper = state.get("gripper_position_m")
    if measured_gripper is None:
        raise ValueError("robot state is missing measured gripper_position_m")
    observation = dict(
        id=uuid.uuid4().hex,
        instruction=instruction,
        images=images,
        q=q,
        robot_state_id=state["state_id"],
        camera_metadata=metadata,
        image_history=[previous, images],
        gripper_position_m=measured_gripper,
    )
    return started, observation, state.get("closed_loop")
