"""Dashboard orchestration that delegates all safety decisions to robot interfaces."""

from __future__ import annotations

import math
import threading
import time
import uuid
from typing import Any

from common import config, joints
from jetson.robot_client import RobotClient, RobotClientError
from robot.motion_test import MotionTestError, status_and_state
from robot.robot_server import SafetyError, validate_limits

from .audit import AuditLog


class DashboardError(RuntimeError):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


class DashboardService:
    """Owns preview lifecycle and operator confirmation, not low-level control."""

    def __init__(
        self,
        robot: RobotClient,
        robot_cfg: dict[str, Any] | None = None,
        *,
        enable_motion: bool = False,
        preview_ttl_s: float = 30.0,
        audit: AuditLog,
    ):
        self.robot = robot
        self.robot_cfg = robot_cfg or config("robot")
        self.enable_motion = bool(enable_motion)
        self.preview_ttl_s = float(preview_ttl_s)
        if not math.isfinite(self.preview_ttl_s) or self.preview_ttl_s <= 0:
            raise ValueError("preview_ttl_s must be a positive finite value")
        self.audit = audit
        self.plans: dict[str, dict[str, Any]] = {}
        self.plan_lock = threading.Lock()
        self.execution_lock = threading.Lock()

    def _error(self, message: str, status_code: int, **details: Any):
        self.audit.record("error", ok=False, message=message, **details)
        raise DashboardError(message, status_code)

    def _robot_call(self, operation, *args, **kwargs):
        try:
            return operation(*args, **kwargs)
        except RobotClientError as exc:
            self.audit.record("error", ok=False, message=str(exc), source="robot_server")
            raise DashboardError(f"Robot server request failed: {exc}", 502) from exc
        except (MotionTestError, SafetyError, ValueError, TypeError, KeyError) as exc:
            self.audit.record("error", ok=False, message=str(exc), source="validation")
            raise DashboardError(str(exc), 422) from exc

    def status(self) -> dict[str, Any]:
        status, state, q = self._robot_call(status_and_state, self.robot, self.robot_cfg)
        return {
            "status": status,
            "state": state,
            "q": q,
            "dashboard_motion_enabled": self.enable_motion,
            "preview_ttl_s": self.preview_ttl_s,
            "constraints": {
                "max_delta_rad": float(self.robot_cfg["max_delta_rad"]),
                "trajectory_duration_s": float(self.robot_cfg["trajectory_duration_s"]),
                "trajectory_duration_min_s": float(self.robot_cfg["trajectory_duration_min_s"]),
                "trajectory_duration_max_s": float(self.robot_cfg["trajectory_duration_max_s"]),
                "expected_state_tolerance_rad": float(
                    self.robot_cfg["expected_state_tolerance_rad"]
                ),
            },
        }

    @staticmethod
    def _check_validation(validation: dict[str, Any], state: dict[str, Any], action: list[float]):
        if not validation.get("valid"):
            raise SafetyError("robot server rejected the proposed action")
        if str(validation.get("state_id")) != str(state["state_id"]):
            raise SafetyError("robot server validated a different state snapshot")
        authoritative = joints(validation.get("state_q"))
        target = joints(validation.get("target_q"))
        expected = [value + delta for value, delta in zip(authoritative, action)]
        if any(abs(actual - wanted) > 1e-12 for actual, wanted in zip(target, expected)):
            raise SafetyError("robot server returned an inconsistent target")
        return authoritative, target

    def preview(self, *, joint: int, displacement: float, duration_s: float) -> dict[str, Any]:
        if not 1 <= joint <= 7:
            self._error("joint must be between 1 and 7", 422, operation="preview")
        if not math.isfinite(displacement) or displacement == 0:
            self._error("displacement must be a finite non-zero value", 422, operation="preview")
        if not math.isfinite(duration_s):
            self._error("trajectory duration must be finite", 422, operation="preview")
        action = [0.0] * 7
        action[joint - 1] = float(displacement)

        status, state, q = self._robot_call(status_and_state, self.robot, self.robot_cfg)
        try:
            hardware = status["mode"] in ("read-only", "hardware")
            proposal = validate_limits(q, action, duration_s, self.robot_cfg, hardware=hardware)
            validation = self._robot_call(
                self.robot.validate, action, duration_s, q, state["state_id"]
            )
            authoritative, target = self._check_validation(validation, state, action)
            tolerance = float(self.robot_cfg["expected_state_tolerance_rad"])
            if any(abs(a - b) > tolerance for a, b in zip(q, authoritative)):
                raise SafetyError("validation state differs from the fresh state")
            if any(abs(a - b) > tolerance for a, b in zip(proposal, target)):
                raise SafetyError("local proposal differs from the robot server target")
        except (SafetyError, ValueError, TypeError, KeyError) as exc:
            self._error(str(exc), 422, operation="preview", joint=joint)

        plan_id = uuid.uuid4().hex
        created_mono = time.monotonic()
        plan = {
            "id": plan_id,
            "joint": joint,
            "displacement": float(displacement),
            "duration_s": float(duration_s),
            "action": action,
            "mode": status["mode"],
            "created_mono": created_mono,
            "expires_mono": created_mono + self.preview_ttl_s,
            "target_q": target,
            "consumed": False,
        }
        with self.plan_lock:
            self._expire_plans_locked(created_mono)
            self.plans[plan_id] = plan
        self.audit.record(
            "preview_validated",
            ok=True,
            plan_id=plan_id,
            joint=joint,
            displacement=float(displacement),
            duration_s=float(duration_s),
            mode=status["mode"],
            before_q=q,
            target_q=target,
        )
        return {
            "plan_id": plan_id,
            "valid": True,
            "joint": joint,
            "displacement": float(displacement),
            "duration_s": float(duration_s),
            "mode": status["mode"],
            "motion_enabled": bool(status.get("motion_enabled")),
            "dashboard_motion_enabled": self.enable_motion,
            "before_q": q,
            "target_q": target,
            "expires_in_s": self.preview_ttl_s,
        }

    def _expire_plans_locked(self, now: float):
        expired = [key for key, value in self.plans.items() if value["expires_mono"] < now]
        for key in expired:
            self.plans.pop(key, None)

    def execute(self, *, plan_id: str, confirmation: str) -> dict[str, Any]:
        if confirmation != "EXECUTE":
            self._error("operator confirmation must be exactly EXECUTE", 422, plan_id=plan_id)
        if not self.enable_motion:
            self._error("dashboard motion is disabled; server started read-only", 403, plan_id=plan_id)
        if not self.execution_lock.acquire(blocking=False):
            self._error("another motion command is already executing", 409, plan_id=plan_id)

        try:
            now = time.monotonic()
            with self.plan_lock:
                self._expire_plans_locked(now)
                plan = self.plans.get(plan_id)
                if plan is None:
                    self._error("unknown or expired motion plan", 422, plan_id=plan_id)
                if plan["consumed"]:
                    self._error("motion plan has already been consumed", 409, plan_id=plan_id)
                plan["consumed"] = True

            status, state, command_q = self._robot_call(
                status_and_state, self.robot, self.robot_cfg
            )
            if status["mode"] != plan["mode"]:
                self._error("robot mode changed after validation", 422, plan_id=plan_id)
            if status["mode"] in ("read-only", "dry-run"):
                self._error("robot server mode does not permit motion", 403, plan_id=plan_id)
            if status["mode"] == "hardware" and not (
                status.get("motion_enabled") and state.get("motion_enabled")
            ):
                self._error("physical motion permission is not enabled", 403, plan_id=plan_id)
            if status["mode"] != "mock":
                if status["mode"] != "hardware":
                    self._error("unsupported robot execution mode", 403, plan_id=plan_id)

            validation = self._robot_call(
                self.robot.validate,
                plan["action"],
                plan["duration_s"],
                command_q,
                state["state_id"],
            )
            try:
                validated_q, current_target = self._check_validation(validation, state, plan["action"])
                if any(abs(a - b) > 1e-12 for a, b in zip(command_q, validated_q)):
                    raise SafetyError("post-confirmation state differs from validation")
            except (SafetyError, ValueError, TypeError, KeyError) as exc:
                self._error(str(exc), 422, plan_id=plan_id)

            result = self._robot_call(
                self.robot.execute,
                plan["action"],
                plan["duration_s"],
                command_q,
                state["state_id"],
                validation["command_id"],
            )
            if not result.get("executed"):
                self._error("robot server did not execute the validated action", 409, plan_id=plan_id)

            _, _, after_q = self._robot_call(status_and_state, self.robot, self.robot_cfg)
            errors = [abs(actual - wanted) for actual, wanted in zip(after_q, current_target)]
            max_error = max(errors)
            tolerance = float(self.robot_cfg["expected_state_tolerance_rad"])
            verification_ok = max_error <= tolerance
            self.audit.record(
                "execution_completed",
                ok=verification_ok,
                plan_id=plan_id,
                joint=plan["joint"],
                displacement=plan["displacement"],
                duration_s=plan["duration_s"],
                before_q=command_q,
                target_q=current_target,
                after_q=after_q,
                max_error_rad=max_error,
                tolerance_rad=tolerance,
            )
            if not verification_ok:
                self._error(
                    f"post-motion verification failed: {max_error:.6f} rad exceeds "
                    f"{tolerance:.6f} rad",
                    500,
                    plan_id=plan_id,
                )
            return {
                "executed": True,
                "plan_id": plan_id,
                "mode": status["mode"],
                "before_q": command_q,
                "target_q": current_target,
                "after_q": after_q,
                "max_error_rad": max_error,
                "verification_passed": True,
            }
        finally:
            self.execution_lock.release()

    def recent_events(self, limit: int = 100) -> list[dict[str, Any]]:
        return self.audit.recent(limit)
