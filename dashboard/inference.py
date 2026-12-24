"""Safe one-shot Jetson-to-RTX VLA inference for the dashboard."""

from __future__ import annotations

import time
import uuid
from typing import Any
from urllib.error import HTTPError
from urllib.request import ProxyHandler, build_opener

from common import config, joints
from jetson.action_buffer import ActionBuffer
from jetson.vla_client import infer


class DashboardInferenceService:
    """Build an observation and fetch one action chunk without robot motion."""

    def __init__(self, cameras, robot, network: dict[str, Any], robot_cfg: dict[str, Any]):
        self.cameras = cameras
        self.robot = robot
        self.network = network
        self.robot_cfg = robot_cfg
        self.http = build_opener(ProxyHandler({}))
        self.task_id = uuid.uuid4().hex

    def run(self, instruction: str) -> dict[str, Any]:
        started = time.monotonic()
        images, metadata, history = self.cameras.observation_frames()
        state = self.robot.state()
        q = joints(state["q"])
        gripper_position_m = state.get("gripper_position_m")
        if gripper_position_m is None:
            raise RuntimeError("robot state is missing measured gripper_position_m")
        observation = {
            "id": uuid.uuid4().hex,
            "task_id": self.task_id,
            "instruction": instruction,
            "images": images,
            "image_history": history,
            "q": q,
            "robot_state_id": state["state_id"],
            "camera_metadata": metadata,
            "gripper_position_m": gripper_position_m,
        }
        url = f"http://{self.network['server_ip']}:{self.network['port']}/infer"
        network_started = time.monotonic()
        try:
            reply = infer(self.http, url, observation, float(self.network["timeout_s"]))
        except HTTPError as exc:
            detail = exc.read(65536).decode(errors="replace")
            raise RuntimeError(f"RTX returned HTTP {exc.code}: {detail}") from exc
        round_trip_ms = (time.monotonic() - network_started) * 1000.0
        safety_valid = True
        safety_message = "Action chunk satisfies robot joint-delta limit"
        try:
            buffer = ActionBuffer(reply, observation["id"], started, self.robot_cfg)
            first_action = buffer.pop()
        except ValueError as exc:
            message = str(exc)
            if not message.startswith("joint delta exceeds limit:"):
                raise
            safety_valid = False
            safety_message = message
            first_action = reply["actions"][0]
        return {
            "id": observation["id"],
            "instruction": instruction,
            "executed": False,
            "url": url,
            "round_trip_ms": round_trip_ms,
            "robot_state_id": state["state_id"],
            "q": q,
            "camera_serials": {
                name: value.get("serial_number") for name, value in metadata.items()
            },
            "reply": reply,
            "actions": reply.get("actions"),
            "first_action": first_action,
            "safety_valid": safety_valid,
            "safety_message": safety_message,
        }
