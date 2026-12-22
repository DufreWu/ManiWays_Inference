"""Read-only connection probes for the remote inference and robot services."""

from __future__ import annotations

import json
import ipaddress
import socket
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

import paramiko


class ConnectionProbe:
    def __init__(self, network: dict[str, Any]):
        self.network = network
        self.http = build_opener(ProxyHandler({}))

    def probe(self, target: str, host: str | None = None) -> dict[str, Any]:
        if target == "inference":
            host = host or str(self.network["server_ip"])
            port = int(self.network["port"])
            return self._tcp(target, host, port, "RTX VLA 推理服务")
        if target == "robot":
            host = host or str(self.network["robot_server_ip"])
            port = int(self.network["robot_server_port"])
            return self._http_robot(target, host, port, "Panda2018 Robot Server")
        raise ValueError("target must be inference or robot")

    def all(self) -> dict[str, Any]:
        return {name: self.probe(name) for name in ("inference", "robot")}

    def login(
        self,
        target: str,
        host: str,
        username: str,
        password: str,
        *,
        restart: bool = False,
        model_mode: str | None = None,
    ) -> dict[str, Any]:
        self._target(target)
        try:
            address = ipaddress.ip_address(host)
        except ValueError as exc:
            raise ValueError("SSH host must be an IP address") from exc
        if not (address.is_private or address.is_loopback):
            raise ValueError("SSH host must be a private or loopback address")
        username = username.strip()
        if not username or "\n" in username or "\r" in username:
            raise ValueError("invalid SSH username")
        if not password:
            raise ValueError("SSH password is required")
        if model_mode not in (None, "mock", "rdt", "pickcube"):
            raise ValueError("model_mode must be mock, rdt or pickcube")
        if target == "robot" and model_mode is not None:
            raise ValueError("model_mode is only supported for inference")

        repo_name = str(self.network.get(
            "inference_repo_name" if target == "inference" else "robot_repo_name",
            "ManiWays_Inference",
        ))
        if target == "inference":
            module = "server.inference_server"
            log_name = "maniways-inference-server.log"
            safe_args = ""
        else:
            module = "robot.robot_server"
            log_name = "maniways-robot-server.log"
            safe_args = " --mode mock"

        model_command = ""
        if target == "inference" and model_mode:
            model_command = (
                f"sed -i -E '0,/^mode:[[:space:]]*.*/s//mode: {model_mode}/' "
                "config/model.yaml\n"
                f"grep -m1 '^mode:' config/model.yaml\n"
            )

        restart_command = ""
        if restart:
            restart_command = f'''listener=$(ss -ltnp 2>/dev/null | awk '$4 ~ /:{self._target(target)[1]}$/ {{print $0}}' | head -n 1)
pid=$(printf '%s' "$listener" | sed -nE 's/.*pid=([0-9]+).*/\\1/p')
if [ -n "$pid" ]; then
  kill "$pid"
  for _ in 1 2 3 4 5; do
    ss -ltn 2>/dev/null | awk '{{print $4}}' | grep -Eq ":${{port}}$" || break
    sleep 1
  done
  ss -ltn 2>/dev/null | awk '{{print $4}}' | grep -Eq ":${{port}}$" && kill -9 "$pid"
fi
'''
        script = f'''set -e
 repo=$(find "$HOME" -maxdepth 4 -type d -name {repo_name!r} -print -quit)
 [ -n "$repo" ]
 cd "$repo"
 {model_command} py="$(command -v python3)"
 for candidate in "$HOME/miniconda3/envs/maniways/bin/python" "$HOME/anaconda3/envs/maniways/bin/python"; do
   [ -x "$candidate" ] && py="$candidate" && break
 done
 port={self._target(target)[1]}
 {restart_command} if ss -ltn 2>/dev/null | awk '{{print $4}}' | grep -Eq ":${{port}}$"; then
   echo already-running
 else
   nohup "$py" -m {module}{safe_args} > /tmp/{log_name} 2>&1 </dev/null &
   echo started:$!
 fi
 '''
        client = paramiko.SSHClient()
        client.load_system_host_keys()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        try:
            client.connect(
                hostname=host,
                username=username,
                password=password,
                look_for_keys=False,
                allow_agent=False,
                timeout=5.0,
                banner_timeout=5.0,
                auth_timeout=5.0,
            )
            _, stdout, stderr = client.exec_command(script, timeout=10.0)
            exit_code = stdout.channel.recv_exit_status()
            output = stdout.read().decode(errors="replace").strip()
            error = stderr.read().decode(errors="replace").strip()
            if exit_code != 0:
                detail = error or "remote command failed"
                raise RuntimeError(f"SSH startup failed: {detail}")
        except paramiko.AuthenticationException as exc:
            client.close()
            password = ""
            raise RuntimeError("SSH authentication failed; check username and password") from exc
        except (paramiko.SSHException, OSError) as exc:
            client.close()
            password = ""
            raise RuntimeError(f"SSH connection failed: {exc}") from exc
        except RuntimeError:
            client.close()
            password = ""
            raise

        deadline = time.monotonic() + 90.0
        while True:
            state = self.probe(target, host)
            if state["connected"]:
                state["started"] = bool(output)
                state["message"] = "remote service is running"
                client.close()
                password = ""
                return state
            if time.monotonic() >= deadline:
                _, log_stdout, _ = client.exec_command(
                    f"tail -n 30 /tmp/{log_name} 2>&1", timeout=5.0
                )
                log_stdout.channel.recv_exit_status()
                log_tail = log_stdout.read().decode(errors="replace").strip()
                client.close()
                password = ""
                state["log_tail"] = log_tail[-2000:] if log_tail else "log is empty"
                state["error"] = (
                    f"SSH connected, but service failed to open the port. {state['log_tail']}"
                )
                return state
            time.sleep(0.5)

    def _target(self, target: str) -> tuple[str, int, str]:
        if target == "inference":
            return str(self.network["server_ip"]), int(self.network["port"]), str(self.network.get("inference_ssh_user", "tiers"))
        if target == "robot":
            return str(self.network["robot_server_ip"]), int(self.network["robot_server_port"]), str(self.network.get("robot_ssh_user", "yubwei"))
        raise ValueError("target must be inference or robot")

    def _base(self, target: str, label: str, host: str, port: int) -> dict[str, Any]:
        return {
            "target": target,
            "label": label,
            "host": host,
            "port": port,
            "connected": False,
            "checked_at": time.time(),
            "configured": True,
            "ssh_user": self._target(target)[2],
        }

    def _tcp(self, target: str, host: str, port: int, label: str) -> dict[str, Any]:
        result = self._base(target, label, host, port)
        started = time.monotonic()
        try:
            with socket.create_connection((host, port), timeout=1.5):
                result.update(connected=True, latency_ms=(time.monotonic() - started) * 1000)
        except (OSError, TimeoutError) as exc:
            result.update(error=str(exc), latency_ms=(time.monotonic() - started) * 1000)
        return result

    def _http_robot(self, target: str, host: str, port: int, label: str) -> dict[str, Any]:
        result = self._base(target, label, host, port)
        started = time.monotonic()
        request = Request(f"http://{host}:{port}/status")
        try:
            with self.http.open(request, timeout=2.0) as response:
                payload = json.loads(response.read(65536))
            result.update(
                connected=True,
                latency_ms=(time.monotonic() - started) * 1000,
                mode=payload.get("mode"),
                motion_enabled=bool(payload.get("motion_enabled")),
                controller_status=payload.get("controller_status"),
            )
        except HTTPError as exc:
            result.update(error=f"HTTP {exc.code}", latency_ms=(time.monotonic() - started) * 1000)
        except (URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            result.update(error=str(exc), latency_ms=(time.monotonic() - started) * 1000)
        return result
