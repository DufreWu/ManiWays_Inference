"""Read-only live camera / robot timing probe. RTX inference requires --rtx."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import time

import numpy as np
from realtime import CAMERAS

from common import config
from .buffers import ObservationProcessor, Streams, STARTUP_GRIP_WAIT_NS
from .camera_capture import Cameras
from .robot_client import RobotClient


class ProbeStreams(Streams):
    """Instrument the read-only producers without changing execution thresholds."""
    def __init__(self, *args, low_latency=False):
        super().__init__(*args, low_latency=low_latency)
        self.previous_grip_ns = None
        self.timings = defaultdict(list)
        self.last_seq = 0
        self.skipped = 0

    def feedback(self):
        started = self.now()
        state = self.robot.state()
        received = self.now()
        self.record_state(state, received)
        self.timings["state_request"].append(received-started)
        interval = self.push_feedback(state, received)
        sample, issues = self.states.inspect_at(received)
        if not issues and sample.state_id == state["state_id"] and not sample.fault:
            self.timings["fresh_arrival"].append(received)
        return interval

    def capture(self):
        started = self.now()
        interval = super().capture()
        published = self.now()
        grabbed = self.cameras.grab_done_ns+self.mapping.offset_ns
        oldest = min(meta["timestamp_ns"] for meta in self.cameras.last_capture_metadata.values())
        sampled = oldest+self.epoch_offset+self.mapping.offset_ns
        self.timings["grab_duration"].append(grabbed-started)
        self.timings["oldest_at_grab_done"].append(grabbed-sampled)
        self.timings["retrieve_convert_store"].append(published-grabbed)
        self.timings["oldest_at_publish"].append(published-sampled)
        return interval

    def record_state(self, state, received):
        # Compute intervals with no fresh gripper feedback, including gaps
        # shorter than one probe tick. Repeated reads do not extend validity.
        sample = state["grip_ns"]
        previous = self.previous_grip_ns
        if received-sample <= self.states.max_age_ns and (previous is None or sample > previous):
            if previous is not None:
                gap = max(sample, received) - (previous + self.states.max_age_ns)
                if gap > 0:
                    self.timings["grip_unavailable"].append(gap)
            self.previous_grip_ns = sample
        if "state_ready_ns" in state:
            self.timings["grip_cache"].append(state["state_ready_ns"]-state["grip_ns"])
            self.timings["response_delivery"].append(received-state["state_ready_ns"])
        seq = state.get("grip_seq", 0)
        if seq > self.last_seq:
            if self.last_seq:
                self.skipped += seq-self.last_seq-1
            self.last_seq = seq
            if state["grip_gap_ns"]:
                self.timings["panda_grip_gap"].append(state["grip_gap_ns"])
                self.timings["panda_grip_read"].append(state["grip_read_ns"])


def probe(stream, samples=100):
    """Report raw capture and measurement age without running A's frame selector."""
    values = defaultdict(list)
    counts = Counter()
    usable = 0
    last = None
    last_grip = None
    misses = []
    start = time.monotonic()
    initial = stream.index
    for _ in range(samples):
        if stream.stop.wait(.05):
            raise RuntimeError(f"capture failed: {stream.failure}") from stream.failure
        t = stream.now()
        frames, _ = stream.images.read(t-200_000_000, t)
        latest = [next((f.stamp for f in reversed(frames[k])
                        if f.stamp.t_available <= t), None) for k in CAMERAS]
        images_ok = False
        if None in latest:
            counts["missing_views"] += 1
        else:
            stamps = [stamp.t_sample for stamp in latest]
            age, skew = t-min(stamps), max(stamps)-min(stamps)
            values["after_publish_wait"].append(t-max(stamp.t_available for stamp in latest))
            values["oldest_image"].append(age)
            values["view_skew"].append(skew)
            images_ok = age <= 100_000_000 and skew <= 40_000_000
            counts["image_over_100ms"] += age > 100_000_000
            counts["skew_over_40ms"] += skew > 40_000_000
        state, issues = stream.states.inspect_at(t)
        if isinstance(stream, ProbeStreams) and issues == ("grip_stale",):
            misses.append(t)
        counts.update(issues)
        counts["stale_state"] += bool(issues)
        if state is None:
            continue
        if state.fault:
            raise RuntimeError(state.fault)
        last = state
        usable += not issues and None not in latest
        counts["joint_ok"] += not issues and images_ok
        for name, stamp in (("arm", state.arm), ("grip", state.grip)):
            values[name+"_age"].append(t-stamp.t_sample)
            values[name+"_at_arrival"].append(stamp.t_available-stamp.t_sample)
        values["poll_wait"].append(t-state.arm.t_available)
        # Measure distinct gripper samples seen by the state producer, not probe ticks.
        for f in stream.states.read(0, t):
            if f.grip.t_available > t or f.grip.t_sample > t:
                continue
            if last_grip is not None:
                if f.grip.t_sample <= last_grip:
                    continue
                values["observed_grip_gap"].append(f.grip.t_sample-last_grip)
            last_grip = f.grip.t_sample
    print(f"valid={usable}/{samples} missing_views={counts['missing_views']} "
          f"stale_state={counts['stale_state']} "
          f"capture_hz={(stream.index-initial)/(time.monotonic()-start):.1f}")
    print(f"latest_views_and_state_ok={counts['joint_ok']}/{samples}")
    if isinstance(stream, ProbeStreams):
        # Observe availability without pausing or modifying the raw 20 Hz ticks.
        if misses and stream.now() < misses[-1]+STARTUP_GRIP_WAIT_NS:
            stream.stop.wait(STARTUP_GRIP_WAIT_NS/1e9)
        fresh = iter(stream.timings["fresh_arrival"][:])
        arrival = next(fresh, None)
        for t in misses:
            while arrival is not None and arrival <= t:
                arrival = next(fresh, None)
            if arrival is not None and arrival-t < STARTUP_GRIP_WAIT_NS:
                values["fresh_after_miss"].append(arrival-t)
        print(f"fresh_within_10ms={len(values.get('fresh_after_miss', []))}/{len(misses)}")
        values.update({key:list(series) for key, series in stream.timings.copy().items() if series and key != "fresh_arrival"})
        gaps = values.get("grip_unavailable", [])
        print(f"grip_gaps={len(gaps)} over_5ms={sum(g > 5_000_000 for g in gaps)} "
              f"over_10ms={sum(g > 10_000_000 for g in gaps)} "
              f"over_20ms={sum(g > 20_000_000 for g in gaps)}")
        if stream.last_seq:
            print(f"unobserved_panda_grip_updates={stream.skipped}")
        else:
            print("Panda gripper read timing unavailable (update Panda server and controller)")
    print(" ".join(f"{key}={counts[key]}" for key in
                   ("no_causal", "arm_stale", "grip_stale", "arm_uncertain", "grip_uncertain",
                    "image_over_100ms", "skew_over_40ms")))
    for name, series in values.items():
        p50, p95, p99, peak = np.percentile(series, [50,95,99,100])/1e6
        print(f"{name}_ms  n={len(series)} p50={p50:.1f} p95={p95:.1f} "
              f"p99={p99:.1f} max={peak:.1f}")
    if last:
        print(f"last_width_m={last.width_m:.6f} single_finger_m={last.gripper_position_m:.6f} "
              f"is_grasped={last.is_grasped}")
    if not usable:
        raise SystemExit("No usable measurements")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--realtime", action="store_true", help="probe raw ImageBuffer and StateBuffer")
    parser.add_argument("--samples", type=int, default=100, help="realtime probe ticks at 50 ms")
    parser.add_argument("--low-latency", action="store_true",
                        help="read-only experiment: SDK-paced capture and adaptive gripper polling")
    parser.add_argument("--rtx", type=int, metavar="N", help="time N read-only inference requests")
    parser.add_argument("--standard-rdt", action="store_true", help="probe the separate RDT-1B benchmark")
    parser.add_argument("--trace-jsonl", help="new file for raw read-only RTX results, without images")
    parser.add_argument("--replay-tasks", type=int, help="replay one frozen A033 input across N read-only tasks")
    parser.add_argument("--seed-probe", action="store_true", help="frozen 2x2 A033 seed test on RTX 8002")
    parser.add_argument("--shadow", action="store_true", help="check fresh A033 windows locally with a Mock guard")
    parser.add_argument("--live-probe", action="store_true", help="fresh frames on read-only RTX 8002, seeds 0/0")
    parser.add_argument("--audit-dir", help="save six verified PNGs and first full-history result for seeds 0/0")
    args = parser.parse_args()
    if args.shadow and (not args.trace_jsonl or args.standard_rdt or args.seed_probe or args.replay_tasks):
        parser.error("--shadow needs fresh A033 --rtx N and --trace-jsonl")
    if args.live_probe and (not args.rtx or args.standard_rdt or args.seed_probe or args.replay_tasks is not None):
        parser.error("--live-probe requires --rtx without frozen replay or standard RDT")
    if args.audit_dir:
        from pathlib import Path
        if not args.seed_probe or Path(args.audit_dir).exists():
            parser.error("--audit-dir requires --seed-probe and a new directory")
    if args.seed_probe:
        if args.replay_tasks is not None or not args.rtx or args.rtx < 2:
            parser.error("--seed-probe requires --rtx N >= 2 and sets its own replay count")
        args.replay_tasks = 4
    if args.replay_tasks is not None and (not args.rtx or args.standard_rdt or args.replay_tasks < 1):
        parser.error("--replay-tasks requires a positive count and --rtx without --standard-rdt")
    if args.trace_jsonl and not args.rtx:
        parser.error("--trace-jsonl requires --rtx N")
    if args.standard_rdt and not args.rtx:
        parser.error("--standard-rdt requires --realtime --rtx N")
    if args.rtx is not None and (not args.realtime or args.rtx < 1):
        parser.error("--rtx needs --realtime and a positive request count")
    if args.low_latency and not args.realtime:
        parser.error("--low-latency requires --realtime")
    if args.samples < 1:
        parser.error("--samples must be positive")
    net, cfg = config("network"), config("robot")
    camera_cfg = dict(config("camera"), pickcube_lossless=True)
    robot = RobotClient(net["robot_server_ip"], net["robot_server_port"], net["robot_timeout_s"])
    status = robot.status()
    if status.get("mode") != "read-only" or status.get("motion_enabled") is not False:
        raise SystemExit("Start Panda2018 in --mode read-only for this probe.")
    if args.realtime:
        if args.rtx:
            from .rtx_probe import check_service, run
            try:
                service = check_service(net, standard=args.standard_rdt, seed_probe=args.seed_probe or args.live_probe)
            except RuntimeError as exc:
                raise SystemExit(str(exc)) from None
        with closing(Cameras(camera_cfg, True)) as cameras:
            mapping = robot.clock_mapping()
            print(f"clock_error_ms={mapping.error_ns/1e6:.3f}", flush=True)
            print(f"low_latency={args.low_latency}")
            with ProbeStreams(cameras, robot, mapping, camera_cfg["serial_numbers"], "probe",
                              low_latency=args.low_latency) as stream:
                if args.rtx:
                    return run(stream, net, args.rtx, service=service, standard=args.standard_rdt,
                               audit_dir=args.audit_dir, shadow=args.shadow,
                               trace=args.trace_jsonl, replay_tasks=args.replay_tasks, seed_probe=args.seed_probe or args.live_probe)
                return probe(stream, args.samples)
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
