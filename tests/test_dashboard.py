import concurrent.futures
import tempfile
import threading
import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from common import config
from dashboard.app import create_app
from dashboard.service import DashboardError
from jetson.robot_client import RobotClient
from robot.robot_server import RobotBackend, create_server as create_robot_server


class DashboardIntegration(unittest.TestCase):
    def setUp(self):
        self.robot_cfg = config("robot")
        self.backend = RobotBackend("mock", self.robot_cfg)
        self.server = create_robot_server("127.0.0.1", 0, self.backend)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.client = RobotClient("127.0.0.1", self.server.server_port)
        self.tempdir = tempfile.TemporaryDirectory()
        self.audit_file = Path(self.tempdir.name) / "audit.jsonl"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.backend.close()
        self.tempdir.cleanup()

    def app(self, *, enabled=False, client=None, ttl=30.0):
        return create_app(
            robot_client=client or self.client,
            robot_cfg=self.robot_cfg,
            enable_motion=enabled,
            audit_file=self.audit_file,
            preview_ttl_s=ttl,
        )

    def preview(self, web):
        result = web.post(
            "/api/preview",
            json={
                "joint": 2,
                "displacement": 0.002,
                "duration_s": self.robot_cfg["trajectory_duration_s"],
            },
        )
        self.assertEqual(result.status_code, 200, result.text)
        return result.json()

    def test_status_and_ui_are_read_only_by_default(self):
        with TestClient(self.app()) as web:
            page = web.get("/")
            self.assertEqual(page.status_code, 200)
            self.assertIn("机器人运行控制台", page.text)
            status = web.get("/api/status")
            self.assertEqual(status.status_code, 200, status.text)
            self.assertFalse(status.json()["dashboard_motion_enabled"])
            self.assertEqual(len(status.json()["q"]), 7)
            connections = web.get("/api/connections")
            self.assertEqual(connections.status_code, 200, connections.text)
            connection_data = connections.json()
            self.assertTrue(connection_data["robot"]["connected"])
            self.assertEqual(connection_data["robot"]["mode"], "mock")
            self.assertIn("connected", connection_data["inference"])
            cameras = web.get("/api/cameras")
            self.assertEqual(cameras.status_code, 200, cameras.text)
            camera_data = cameras.json()
            self.assertFalse(camera_data["live"])
            self.assertEqual([view["id"] for view in camera_data["views"]], ["front", "left", "wrist"])
            self.assertEqual([view["model"] for view in camera_data["views"]], ["ZED", "ZED", "ZED Mini"])
            self.assertTrue(all(view["image"] for view in camera_data["views"]))
            plan = self.preview(web)
            self.assertTrue(plan["valid"])
            self.assertAlmostEqual(plan["target_q"][1], plan["before_q"][1] + 0.002)
            before = self.client.state()["q"]
            denied = web.post(
                "/api/execute",
                json={"plan_id": plan["plan_id"], "confirmation": "EXECUTE"},
            )
            self.assertEqual(denied.status_code, 403)
            self.assertEqual(self.client.state()["q"], before)
            self.assertEqual(self.client.status()["actions_executed"], 0)

    def test_stop_permission_and_latch(self):
        with TestClient(self.app()) as web:
            self.assertEqual(web.post("/api/closed-loop/stop").status_code, 403)
        with TestClient(self.app(enabled=True)) as web:
            self.assertTrue(web.post("/api/closed-loop/stop").json()["stop_confirmed"])
            self.assertTrue(web.get("/api/status").json()["state"]["stop_requested"])

    def test_enabled_mock_mode_executes_and_verifies_once(self):
        with TestClient(self.app(enabled=True)) as web:
            plan = self.preview(web)
            executed = web.post(
                "/api/execute",
                json={"plan_id": plan["plan_id"], "confirmation": "EXECUTE"},
            )
            self.assertEqual(executed.status_code, 200, executed.text)
            body = executed.json()
            self.assertTrue(body["executed"])
            self.assertTrue(body["verification_passed"])
            self.assertEqual(self.client.status()["actions_executed"], 1)
            replay = web.post(
                "/api/execute",
                json={"plan_id": plan["plan_id"], "confirmation": "EXECUTE"},
            )
            self.assertEqual(replay.status_code, 409)
            events = web.get("/api/events").json()["events"]
            self.assertTrue(any(item["event"] == "preview_validated" for item in events))
            self.assertTrue(any(item["event"] == "execution_completed" for item in events))
            self.assertTrue(self.audit_file.exists())
            self.assertIn("execution_completed", self.audit_file.read_text())

    def test_rejects_unvalidated_stale_and_unconfirmed_plans(self):
        with TestClient(self.app(enabled=True, ttl=0.01)) as web:
            unknown = web.post(
                "/api/execute",
                json={"plan_id": "not-a-plan", "confirmation": "EXECUTE"},
            )
            self.assertEqual(unknown.status_code, 422)
            plan = self.preview(web)
            unconfirmed = web.post(
                "/api/execute",
                json={"plan_id": plan["plan_id"], "confirmation": "execute"},
            )
            self.assertEqual(unconfirmed.status_code, 422)
            time.sleep(0.02)
            stale = web.post(
                "/api/execute",
                json={"plan_id": plan["plan_id"], "confirmation": "EXECUTE"},
            )
            self.assertEqual(stale.status_code, 422)
            self.assertEqual(self.client.status()["actions_executed"], 0)

    def test_concurrent_execution_is_rejected(self):
        entered = threading.Event()

        class SlowClient:
            def __init__(self, delegate):
                self.delegate = delegate

            def status(self):
                return self.delegate.status()

            def state(self):
                return self.delegate.state()

            def validate(self, *args, **kwargs):
                return self.delegate.validate(*args, **kwargs)

            def execute(self, *args, **kwargs):
                entered.set()
                time.sleep(0.15)
                return self.delegate.execute(*args, **kwargs)

        app = self.app(enabled=True, client=SlowClient(self.client))
        service = app.state.dashboard
        first = service.preview(
            joint=2,
            displacement=0.001,
            duration_s=self.robot_cfg["trajectory_duration_s"],
        )
        second = service.preview(
            joint=3,
            displacement=0.001,
            duration_s=self.robot_cfg["trajectory_duration_s"],
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            running = pool.submit(
                service.execute, plan_id=first["plan_id"], confirmation="EXECUTE"
            )
            self.assertTrue(entered.wait(1.0))
            concurrent_call = pool.submit(
                service.execute, plan_id=second["plan_id"], confirmation="EXECUTE"
            )
            with self.assertRaises(DashboardError) as error:
                concurrent_call.result(timeout=1.0)
            self.assertEqual(error.exception.status_code, 409)
            self.assertTrue(running.result(timeout=2.0)["executed"])
        self.assertEqual(self.client.status()["actions_executed"], 1)

    def test_invalid_joint_limits_are_rejected_without_execution(self):
        with TestClient(self.app()) as web:
            rejected = web.post(
                "/api/preview",
                json={
                    "joint": 1,
                    "displacement": self.robot_cfg["max_delta_rad"] + 0.001,
                    "duration_s": self.robot_cfg["trajectory_duration_s"],
                },
            )
            self.assertEqual(rejected.status_code, 422)
            self.assertEqual(self.client.status()["actions_executed"], 0)


if __name__ == "__main__":
    unittest.main()
