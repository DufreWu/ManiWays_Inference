"""Read-only live camera / robot timing probe. Does not contact RTX."""
from contextlib import closing
import time

from common import config
from .buffers import ObservationProcessor
from .camera_capture import Cameras
from .robot_client import RobotClient


def main():
    net, cfg = config("network"), config("robot")
    camera_cfg = dict(config("camera"), pickcube_lossless=True)
    robot = RobotClient(net["robot_server_ip"], net["robot_server_port"], net["robot_timeout_s"])
    status = robot.status()
    if status.get("mode") != "read-only" or status.get("motion_enabled") is not False:
        raise SystemExit("Start Panda2018 in --mode read-only for this probe.")
    print("All view timings in ms, ordered front / left / wrist.")
    instruction = config("model")["instruction"]
    with closing(Cameras(camera_cfg, True)) as cameras:
        with ObservationProcessor(cameras, robot, camera_cfg, cfg, True) as stream:
            for i in range(10):
                try:
                    stamp, obs, _ = stream.observe(instruction, history=i > 0)
                except (TimeoutError, RuntimeError) as exc:
                    raise SystemExit(f"Frame {i}: {exc}") from None
                print(f"Frame {i} age_ms={(time.monotonic()-stamp)*1000:.1f} "
                      f"gripper_m={obs['gripper_position_m']:.6f} "
                      f"{stream.last_sync} {stream.camera_stats} {stream.state_stats}", flush=True)
                time.sleep(.1)


if __name__ == "__main__":
    main()
