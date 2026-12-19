import time
import uuid

from common import joints


def observe(cameras, controller, instruction, *, image_history=None, gripper_position_m=None):
    started = time.monotonic()
    images = cameras.capture()
    controller.stdin.write("state\n")
    controller.stdin.flush()
    q = joints(list(map(float, controller.stdout.readline().split())))
    return started, dict(
        id=uuid.uuid4().hex,
        instruction=instruction,
        images=images,
        q=q,
        camera_metadata=cameras.last_capture_metadata,
        image_history=list(image_history) if image_history is not None else None,
        gripper_position_m=gripper_position_m,
    )
