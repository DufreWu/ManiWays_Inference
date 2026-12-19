import time
import uuid

from common import joints


def observe(cameras, robot, instruction, *, image_history=None, gripper_position_m=None):
    started = time.monotonic()
    images = cameras.capture()
    state = robot.state()
    q = joints(state["q"])
    return started, dict(
        id=uuid.uuid4().hex,
        instruction=instruction,
        images=images,
        q=q,
        robot_state_id=state["state_id"],
        camera_metadata=cameras.last_capture_metadata,
        image_history=list(image_history) if image_history is not None else None,
        gripper_position_m=gripper_position_m,
    )
