# ManiWays Robot Dashboard

A lightweight FastAPI dashboard for observing the Panda2018 robot service and safely previewing single-joint relative motions. The dashboard delegates state retrieval, validation, command IDs, joint limits, freshness checks and execution to the existing `RobotClient`, `robot.motion_test` helpers and Panda2018 Robot Server. It does not contain a second low-level controller.

## Safety model

- The dashboard starts **read-only**. It can display state and validate previews, but cannot call `/action`.
- Physical execution requires both `--enable-motion` on the dashboard and `hardware --enable-motion` on Panda2018.
- The operator must enter exactly `EXECUTE` and submit a previously validated dashboard plan.
- At confirmation time, the dashboard discards the preview's old robot command token, fetches a fresh state, revalidates the command, and executes only that new one-time `command_id`.
- A process-local nonblocking lock rejects concurrent motion commands. Panda2018 still independently rejects duplicate commands and stale snapshots.
- Read-only, dry-run, invalid limit, stale plan and incorrect confirmation paths never call Robot Server `/action`.
- Every preview, validation result, execution verification and error is written to a JSON-lines audit file.

The dashboard does not replace the Franka emergency stop, collision assessment, workspace clearance, risk controls or hardware process safeguards.

## Install

On the Jetson or an operator workstation, activate the existing environment and install the repository requirements:

```bash
conda env update -f environment.yml
pip install -r requirements.txt
```

FastAPI, Uvicorn and HTTPX are included in the updated requirements for serving and testing.

## Deploy on Jetson

1. Ensure `config/network.yaml` points to Panda2018's Robot Server, not the Control Box FCI address:
   - `robot_server_ip`: `192.168.8.101`
   - `robot_server_port`: `9000`
2. Confirm Panda2018 and Jetson can reach each other on the trusted isolated network.
3. Start Panda2018 in the desired safe mode. Begin with mock or read-only:

```bash
python3 -m robot.robot_server --mode mock
# or, when the libfranka controller is built on Panda2018:
python3 -m robot.robot_server --mode read-only
```

4. Start the dashboard from the repository root on Jetson. It is read-only by default:

```bash
python3 -m dashboard --host 0.0.0.0 --port 8080
```

This default starts with synthetic camera frames, so the UI and API can be tested without holding physical camera devices. To open the three configured cameras, use:

```bash
python3 -m dashboard --host 0.0.0.0 --port 8080 --cameras
```

`config/camera.yaml` maps two ZED cameras to `front` and `left`, and the ZED Mini to `wrist`. Verify all three serial numbers before starting. The dashboard acquires the cameras exclusively, so stop another `jetson.vla_client` camera process first; the robot motion safety workflow is unchanged.

Open `http://192.168.50.72:8080`. For SSH-only access, bind to localhost and forward the port:

```bash
python3 -m dashboard --host 127.0.0.1 --port 8080
ssh -N -L 8080:127.0.0.1:8080 <jetson-user>@192.168.50.72
```

The endpoint has no authentication. Restrict port 8080 with host firewall rules and do not expose it to an untrusted network.

## Explicit motion enablement

After site risk assessment and Panda2018 hardware preparation, independently start the robot server with physical motion enabled:

```bash
python3 -m robot.robot_server --mode hardware --enable-motion
```

Then separately start the dashboard with its own motion permission:

```bash
python3 -m dashboard --host 127.0.0.1 --port 8080 --enable-motion
```

The UI still requires target preview and exact `EXECUTE` confirmation. Do not set `DASHBOARD_ENABLE_MOTION` in a service manager unless an explicit operational approval process is in place. The command-line flag is preferred because the enablement is visible in the process command.

Logs default to `dashboard/logs/motion_audit.jsonl`; override with `--audit-file PATH`. Ensure this location has restricted write access and is retained according to site policy.

## API

- `GET /api/status`: live server status, seven joint positions, dashboard permission and limits.
- `GET /api/cameras`: one synchronized JPEG snapshot containing the `front`, `left`, and `wrist` views plus serial, model and timestamp metadata.
- `POST /api/preview`: validate and preview one relative joint displacement.
- `POST /api/execute`: consume a valid preview with `confirmation: "EXECUTE"` and execute only after fresh revalidation.
- `GET /api/events`: recent in-process audit events.

The implementation is separated into `app.py` (HTTP/UI), `service.py` (workflow and safety orchestration), `cameras.py` (thread-safe three-camera snapshots), `audit.py` (recording), and `static/` (browser UI). Future camera frames, inference controls and movement-style providers can be added as separate dashboard adapters without changing the robot workflow.

## Mock integration tests

Run from the repository root; these tests start only a mock RobotBackend on a random local port:

```bash
cmake -S . -B build -DWITH_FRANKA=OFF
cmake --build build --target franka_controller -j4
python3 -m unittest tests.test_dashboard -v
```

No test starts hardware mode or calls a physical controller.
