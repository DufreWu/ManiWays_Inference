"""CLI launcher for the ManiWays FastAPI dashboard."""

import argparse
from pathlib import Path

import uvicorn

from common import ROOT, config
from jetson.robot_client import RobotClient

from .app import create_app


def main():
    net = config("network")
    robot_cfg = config("robot")
    parser = argparse.ArgumentParser(description="ManiWays operator robot dashboard")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--robot-host", default=net["robot_server_ip"])
    parser.add_argument("--robot-port", type=int, default=net["robot_server_port"])
    parser.add_argument("--enable-motion", action="store_true")
    parser.add_argument(
        "--audit-file",
        type=Path,
        default=ROOT / "dashboard" / "logs" / "motion_audit.jsonl",
    )
    parser.add_argument(
        "--cameras",
        action="store_true",
        help="open two ZED cameras and one ZED Mini by configured serial number",
    )
    args = parser.parse_args()
    client = RobotClient(
        args.robot_host,
        args.robot_port,
        max(float(net["robot_timeout_s"]), float(robot_cfg["trajectory_duration_max_s"]) + 1.0),
    )
    app = create_app(
        robot_client=client,
        robot_cfg=robot_cfg,
        enable_motion=args.enable_motion,
        audit_file=args.audit_file,
        live_cameras=args.cameras,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
