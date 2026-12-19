"""FastAPI entry point for the operator dashboard."""

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from common import ROOT, config
from jetson.robot_client import RobotClient

from .audit import AuditLog
from .service import DashboardError, DashboardService


class PreviewRequest(BaseModel):
    joint: int = Field(..., ge=1, le=7)
    displacement: float
    duration_s: float


class ExecuteRequest(BaseModel):
    plan_id: str = Field(..., min_length=1)
    confirmation: str


def create_app(
    *,
    robot_client: RobotClient | None = None,
    robot_cfg: dict | None = None,
    enable_motion: bool = False,
    audit_file: Path | str | None = None,
    preview_ttl_s: float = 30.0,
) -> FastAPI:
    net = config("network")
    timeout = max(float(net["robot_timeout_s"]), float((robot_cfg or config("robot"))["trajectory_duration_max_s"]) + 1.0)
    client = robot_client or RobotClient(
        net["robot_server_ip"], net["robot_server_port"], timeout
    )
    log_path = audit_file or ROOT / "dashboard" / "logs" / "motion_audit.jsonl"
    audit = AuditLog(log_path)
    service = DashboardService(
        client,
        robot_cfg,
        enable_motion=enable_motion,
        preview_ttl_s=preview_ttl_s,
        audit=audit,
    )

    app = FastAPI(
        title="ManiWays Robot Dashboard",
        description="Read-only by default; motion requires server and operator enablement.",
        version="1.0.0",
    )
    app.state.dashboard = service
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
        return call(service.status)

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

    return app


def _environment_enabled() -> bool:
    return os.environ.get("DASHBOARD_ENABLE_MOTION", "").lower() in {"1", "true", "yes", "on"}


app = create_app(
    enable_motion=_environment_enabled(),
    audit_file=os.environ.get("DASHBOARD_AUDIT_FILE"),
)
