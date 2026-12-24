"""FastAPI entry point for the operator dashboard."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from common import ROOT, config
from jetson.robot_client import RobotClient, RobotClientError
from jetson.task_monitor import task_info

from .audit import AuditLog
from .cameras import CameraDashboardService
from .connections import ConnectionProbe
from .inference import DashboardInferenceService
from .service import DashboardError, DashboardService


class PreviewRequest(BaseModel):
    joint: int = Field(..., ge=1, le=7)
    displacement: float
    duration_s: float


class ExecuteRequest(BaseModel):
    plan_id: str = Field(..., min_length=1)
    confirmation: str


class ConnectionRequest(BaseModel):
    host: str = Field(..., min_length=1, max_length=255)
    username: str = Field(..., min_length=1, max_length=128)
    password: str = Field(..., min_length=1, max_length=1024)
    restart: bool = False
    model_mode: Optional[str] = None


class InferenceRequest(BaseModel):
    instruction: str = Field(..., min_length=1, max_length=4096)


def create_app(
    *,
    robot_client: RobotClient | None = None,
    robot_cfg: dict | None = None,
    enable_motion: bool = False,
    audit_file: Path | str | None = None,
    preview_ttl_s: float = 30.0,
    camera_cfg: dict | None = None,
    live_cameras: bool = False,
    cameras=None,
) -> FastAPI:
    net = config("network")
    timeout = max(float(net["robot_timeout_s"]), float((robot_cfg or config("robot"))["trajectory_duration_max_s"]) + 1.0)
    client = robot_client or RobotClient(
        net["robot_server_ip"], net["robot_server_port"], timeout
    )
    robot_url = urlsplit(getattr(client, "base_url", ""))
    if robot_url.hostname and robot_url.port:
        net = dict(net)
        net["robot_server_ip"] = robot_url.hostname
        net["robot_server_port"] = robot_url.port
    log_path = audit_file or ROOT / "dashboard" / "logs" / "motion_audit.jsonl"
    audit = AuditLog(log_path)
    service = DashboardService(
        client,
        robot_cfg,
        enable_motion=enable_motion,
        preview_ttl_s=preview_ttl_s,
        audit=audit,
    )
    camera_service = CameraDashboardService(
        camera_cfg or config("camera"), live=live_cameras, cameras=cameras
    )
    connection_probe = ConnectionProbe(net)
    inference_service = DashboardInferenceService(
        camera_service, client, net, robot_cfg or config("robot")
    )

    app = FastAPI(
        title="ManiWays Robot Dashboard",
        description="Read-only by default; motion requires server and operator enablement.",
        version="1.0.0",
    )
    app.state.dashboard = service
    app.state.cameras = camera_service
    app.state.connections = connection_probe
    static_dir = ROOT / "dashboard" / "static"
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    def call(operation, *args, **kwargs):
        try:
            return operation(*args, **kwargs)
        except DashboardError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(static_dir / "index.html")

    @app.get("/api/status")
    def status():
        data = call(service.status)
        data["task"] = task_info(data["state"].get("task_id"))
        return data

    @app.post("/api/closed-loop/stop")
    def stop_loop():
        if not enable_motion:
            raise HTTPException(status_code=403, detail="控制台处于只读模式")
        try:
            result = client.stop_loop()
        except RobotClientError as exc:
            audit.record("stop", ok=False, message=str(exc))
            raise HTTPException(status_code=502, detail="未确认停止，请检查现场") from exc
        audit.record("stop", ok=result.get("stop_confirmed") is True)
        return result

    @app.post("/api/preview")
    def preview(request: PreviewRequest):
        return call(
            service.preview,
            joint=request.joint,
            displacement=request.displacement,
            duration_s=request.duration_s,
        )

    @app.post("/api/execute")
    def execute(request: ExecuteRequest):
        return call(
            service.execute,
            plan_id=request.plan_id,
            confirmation=request.confirmation,
        )

    @app.get("/api/events")
    def events(limit: int = Query(100, ge=1, le=500)):
        return {"events": service.recent_events(limit)}

    @app.get("/api/connections")
    def connections():
        return connection_probe.all()

    @app.post("/api/connections/{target}/connect")
    def connect(target: str, request: ConnectionRequest):
        try:
            return connection_probe.login(
                target, request.host, request.username, request.password,
                restart=request.restart,
                model_mode=request.model_mode,
            )
        except ValueError as exc:
            status_code = 404 if str(exc) == "target must be inference or robot" else 422
            raise HTTPException(status_code=status_code, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.post("/api/inference")
    def run_inference(request: InferenceRequest):
        try:
            return inference_service.run(request.instruction)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"VLA inference failed: {exc}") from exc

    @app.get("/api/cameras")
    def camera_snapshot():
        try:
            return camera_service.snapshot()
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Camera capture failed: {exc}") from exc

    @app.on_event("shutdown")
    def close_cameras():
        camera_service.close()

    return app


def _environment_enabled() -> bool:
    return os.environ.get("DASHBOARD_ENABLE_MOTION", "").lower() in {"1", "true", "yes", "on"}


app = create_app(
    enable_motion=_environment_enabled(),
    audit_file=os.environ.get("DASHBOARD_AUDIT_FILE"),
)
