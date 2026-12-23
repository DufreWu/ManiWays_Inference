"""Scene-grouped PickCubeToTray data; see docs/rdt170m_training_spec.md."""

import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np

from configs.state_vec import STATE_VEC_IDX_MAPPING


def _h5py():
    """Import the optional training-data dependency only when HDF5 is used."""
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError("HDF5 dataset access requires the h5py package") from exc
    return h5py


DATASET_NAME = "pickcube_to_tray"
INSTRUCTION = "Pick up the cube, carry it sideways into the tray, release it, and withdraw."
AIR_GOAL_DATASET_NAME = "pickcube_air_goal"
AIR_GOAL_INSTRUCTION = "Pick up the cube, move it to the green airborne target, and hold it still."
ACTION_CHUNK_SIZE = 64
IMG_HISTORY_SIZE = 2
CONTROL_FREQUENCY = 20
STATE_DIM = 128
SAMPLING_POLICY = "uniform_scene_then_uniform_episode_then_uniform_timestep"
FIXED_SPLIT_POLICY = "fixed_cube_positions_80_20_v1"
CAMERA_SLOTS = {
    "cam_high": "external",
    "cam_right_wrist": "wrist",
    "cam_left_wrist": "external_top",
}
STATE_INDICES = [
    STATE_VEC_IDX_MAPPING[f"right_arm_joint_{joint_index}_pos"]
    for joint_index in range(7)
] + [STATE_VEC_IDX_MAPPING["right_gripper_open"]]
JOINT_NAMES = [f"panda_joint{joint_index}" for joint_index in range(1, 8)] + [
    "panda_finger_joint1", "panda_finger_joint2"
]


def resolve_path(path):
    expanded = os.path.expandvars(os.path.expanduser(str(path)))
    if "$" in expanded:
        raise ValueError(f"Unresolved environment variable in path: {path}")
    return Path(expanded).resolve()


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _payload_sha256(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _dense(file, name):
    _require(name in file and isinstance(file[name], _h5py().Dataset),
             f"{file.filename}: {name} must be a dense dataset")
    values = file[name][:]
    _require(values.dtype.kind in "biuf" and np.isfinite(values).all(),
             f"{file.filename}: nonfinite or nonnumeric {name}")
    return values


def _read_trajectory(file, entry):
    _require(file.attrs.get("schema_version") == 1 and file.attrs.get("write_complete"),
             f"{file.filename}: incomplete or unsupported HDF5")
    metadata = json.loads(file["meta/json"][()])
    for key in ("execution_id", "batch_id", "scene_key"):
        _require(metadata.get(key) == entry[key], f"{file.filename}: {key} mismatch")
    _require(metadata.get("status") == "success", f"{file.filename}: not successful")
    air_goal = entry.get("dataset_name") == AIR_GOAL_DATASET_NAME
    _require((metadata.get("scene_id") if air_goal else metadata.get("tray_sampling", {}).get("scene_id")) == entry["scene_id"],
             f"{file.filename}: scene_id mismatch")
    if air_goal:
        _require(metadata.get("instruction") == AIR_GOAL_INSTRUCTION
                 and metadata.get("group") == entry["group"]
                 and metadata.get("collection_scene") == entry["collection_scene"]
                 and metadata.get("collection_quality", {}).get("native_success") is True
                 and metadata.get("collection_quality", {}).get("quality_pass") is True,
                 f"{file.filename}: incompatible air-goal instruction, scene or quality")
    _require(metadata.get("control_mode") == "pd_joint_pos"
             and metadata.get("control_frequency_hz") == CONTROL_FREQUENCY,
             f"{file.filename}: expected pd_joint_pos at 20 Hz")
    environment = metadata.get("environment_config", {})
    _require(environment.get("env_id") == ("PickCubeAirGoal-v1" if air_goal else "PickCubeToTray-v1")
             and environment.get("robot_uids") == "panda",
             f"{file.filename}: unexpected task or robot")
    _require(metadata.get("joint_names") == JOINT_NAMES
             and metadata.get("joint_units") == ["rad"] * 7 + ["m"] * 2,
             f"{file.filename}: incompatible joint order or units")
    definition = metadata.get("action_definition", {})
    _require(definition.get("shape") == [8]
             and definition.get("arm_indices") == list(range(7))
             and definition.get("gripper_index") == 7
             and definition.get("arm") == "absolute joint target, rad, not normalized",
             f"{file.filename}: incompatible action semantics")
    gripper = metadata.get("gripper_definition", {})
    _require(gripper.get("action_range") == [-1, 1]
             and gripper.get("joint_target_range_m") == [-0.01, 0.04]
             and gripper.get("open") == 1 and gripper.get("close") == -1
             and gripper.get("mimic_ratio") == 1,
             f"{file.filename}: incompatible gripper semantics")
    qpos = _dense(file, "observations/qpos")
    actions = _dense(file, "action")
    times = _dense(file, "time/state")
    success = _dense(file, "signals/success")
    num_steps = entry["num_steps"]
    _require(num_steps > 0 and actions.shape == (num_steps, 8)
             and qpos.shape == (num_steps + 1, 9)
             and times.shape == (num_steps + 1,)
             and success.shape == (num_steps + 1,) and success[-1] == 1,
             f"{file.filename}: invalid T/T+1 shape or terminal success")
    _require(np.allclose(np.diff(times), 1 / CONTROL_FREQUENCY, rtol=0, atol=1e-6),
             f"{file.filename}: expected consecutive 20 Hz states")
    payload_hash = _payload_sha256(qpos, actions, times)
    if "payload_sha256" in entry:
        _require(payload_hash == entry["payload_sha256"],
                 f"{file.filename}: state/action/time payload changed")
    return qpos, actions, payload_hash


def _validate_images(file, entry, camera_config):
    visual = json.loads(file["meta/visual_observations_json"][()])
    _require(visual.get("complete") is True and visual.get("physics_steps") == 0,
             f"{file.filename}: incomplete or non-state RGB export")
    source = visual["source"]
    _require(source["source_sha256"] == entry["source_sha256"],
             f"{file.filename}: RGB source hash mismatch")
    for key in ("execution_id", "batch_id", "scene_key"):
        _require(source["source_identity"].get(key) == entry[key],
                 f"{file.filename}: RGB source {key} mismatch")
    _require(visual["protocol"]["camera_config"] == camera_config,
             f"{file.filename}: camera configuration mismatch")
    if entry.get("rgb_camera_version") is not None:
        _require(visual["protocol"].get("camera_version") == entry["rgb_camera_version"],
                 f"{file.filename}: RGB camera/image version mismatch")
    num_steps = entry["num_steps"]
    _require(np.array_equal(_dense(file, "image_alignment/state_index"),
                            np.arange(num_steps + 1)),
             f"{file.filename}: image state indices mismatch")
    _require(np.array_equal(_dense(file, "image_alignment/next_action_index"),
                            np.append(np.arange(num_steps), -1)),
             f"{file.filename}: image action indices mismatch")
    for camera in CAMERA_SLOTS.values():
        dataset = file[f"observations/images/{camera}"]
        resolution = 384 if entry.get("dataset_name") == AIR_GOAL_DATASET_NAME else 256
        _require(isinstance(dataset, _h5py().Dataset)
                 and dataset.shape == (num_steps + 1, resolution, resolution, 3)
                 and dataset.dtype == np.uint8
                 and dataset.attrs.get("color_space") == "RGB"
                 and dataset.attrs.get("axis_order") == "THWC",
                 f"{file.filename}: incompatible {camera} images")


def _image_history(file, step_id):
    sample = {}
    start = max(0, step_id - IMG_HISTORY_SIZE + 1)
    history_mask = np.arange(step_id - IMG_HISTORY_SIZE + 1, step_id + 1) >= 0
    for slot, camera in CAMERA_SLOTS.items():
        frames = file[f"observations/images/{camera}"][start:step_id + 1]
        if len(frames) < IMG_HISTORY_SIZE:
            frames = np.concatenate((np.repeat(frames[:1], IMG_HISTORY_SIZE - len(frames), axis=0), frames))
        sample[slot] = frames
        sample[f"{slot}_mask"] = history_mask.copy()
    return sample


def fill_state(values):
    values = np.asarray(values, dtype=np.float32)
    _require(values.shape[-1] == 8, "Expected eight state/action entries")
    unified = np.zeros(values.shape[:-1] + (STATE_DIM,), dtype=np.float32)
    unified[..., STATE_INDICES] = values
    return unified


class PickCubeNormalization:
    def __init__(self, statistics):
        self.statistics = statistics
        for kind in ("state", "action"):
            lower = np.asarray(statistics[f"{kind}_min"], dtype=np.float64)
            upper = np.asarray(statistics[f"{kind}_max"], dtype=np.float64)
            _require(lower.shape == upper.shape == (8,)
                     and np.isfinite(lower).all() and np.isfinite(upper).all()
                     and np.all(upper >= lower), f"Invalid {kind} min/max")

    def normalize(self, values, kind):
        lower = np.asarray(self.statistics[f"{kind}_min"], dtype=np.float64)
        span = np.asarray(self.statistics[f"{kind}_max"], dtype=np.float64) - lower
        values = np.asarray(values, dtype=np.float64)
        _require(values.shape[-1] == 8 and np.isfinite(values).all(),
                 f"Invalid {kind} values")
        normalized = 2 * (values - lower) / np.where(span == 0, 1, span) - 1
        return np.where(span == 0, 0, normalized).astype(np.float32)

    def encode_state(self, qpos):
        qpos = np.asarray(qpos)
        _require(qpos.shape[-1] == 9, "Expected seven joints and both measured fingers")
        return fill_state(self.normalize(qpos[..., :8], "state"))

    def decode_action(self, unified_action):
        unified_action = np.asarray(unified_action)
        _require(unified_action.shape[-1] == STATE_DIM, "Expected a 128-D RDT action")
        values = unified_action[..., STATE_INDICES].astype(np.float64)
        _require(np.isfinite(values).all(), "Nonfinite predicted action")
        lower = np.asarray(self.statistics["action_min"], dtype=np.float64)
        span = np.asarray(self.statistics["action_max"], dtype=np.float64) - lower
        return ((values + 1) * span / 2 + lower).astype(np.float32)


def _fixed_scene_splits(scene_records, plan):
    _require(plan.get("version") == 1 and plan.get("policy") == FIXED_SPLIT_POLICY
             and plan.get("scene_counts") == {"train": 80, "test": 20}
             and plan.get("training_validation") is False, "Invalid fixed split plan")
    positions = np.asarray(plan["test_cube_positions_xy"], dtype=np.float64)
    _require(positions.shape == (5, 2) and np.isfinite(positions).all(),
             "Expected five finite held-out cube positions")
    test_positions = {tuple(position) for position in positions}
    _require(len(test_positions) == 5, "Duplicate held-out cube position")
    _require(len(scene_records) == 100
             and len({record["label"] for record in scene_records}) == 100
             and len({record["tray_sampling"]["scene_id"] for record in scene_records}) == 100,
             "Expected 100 unique labeled scenes")
    position_areas = {}
    splits = {"train": [], "test": []}
    selected = []
    for record in scene_records:
        sample = record["tray_sampling"]
        position = tuple(sample["source_condition"]["object_position_xy"])
        areas = position_areas.setdefault(position, [])
        areas.append(sample["area_id"])
        split = "test" if position in test_positions else "train"
        splits[split].append(sample["scene_id"])
        if split == "test":
            selected.append({"label": record["label"], "scene_id": sample["scene_id"]})
    _require(len(position_areas) == 25 and all(
        sorted(areas) == ["T1", "T2", "T3", "T4"] for areas in position_areas.values()),
        "Expected 25 cube positions with all four tray areas")
    _require({name: len(values) for name, values in splits.items()} == plan["scene_counts"],
             "Fixed split scene counts disagree")
    _require(sorted(selected, key=lambda record: record["label"]) == plan["test_scenes"],
             "Fixed test scene identities or labels disagree")
    return {name: sorted(values) for name, values in splits.items()}


def _write_scene_lists(manifest, output_dir):
    fields = ("label", "scene_id", "scene_key", "condition_id", "cube_x_m", "cube_y_m",
              "cube_yaw_degrees", "tray_area", "tray_x_m", "tray_y_m", "attempts",
              "success", "failed", "interrupted")
    for split, scene_ids in manifest["splits"].items():
        records = [record for record in manifest["scene_records"]
                   if record["tray_sampling"]["scene_id"] in scene_ids]
        provenance = {key: manifest[key] for key in (
            "batch_id", "source_batch_root", "source_index_sha256", "source_summary_sha256",
            "tray_manifest_sha256", "split_plan", "split_plan_sha256", "camera_config")}
        with (output_dir / f"{split}_scenes.json").open("x") as stream:
            json.dump({"version": 1, "split": split, **provenance, "scenes": records},
                      stream, indent=2, allow_nan=False)
            stream.write("\n")
        with (output_dir / f"{split}_scenes.csv").open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for record in records:
                sample = record["tray_sampling"]
                condition = sample["source_condition"]
                counts = Counter(execution["status"] for execution in record["executions"])
                writer.writerow({
                    "label": record["label"], "scene_id": sample["scene_id"],
                    "scene_key": record["scene_key"], "condition_id": record["condition_id"],
                    "cube_x_m": condition["object_position_xy"][0],
                    "cube_y_m": condition["object_position_xy"][1],
                    "cube_yaw_degrees": condition["object_yaw_degrees"],
                    "tray_area": sample["area_id"], "tray_x_m": sample["goal_position_xy"][0],
                    "tray_y_m": sample["goal_position_xy"][1], "attempts": sum(counts.values()),
                    **{status: counts[status] for status in ("success", "failed", "interrupted")},
                })


def prepare_manifest(batch_root, output, split_seed=20261015, split_plan_path=None):
    batch_root, output = resolve_path(batch_root), resolve_path(output)
    if output.exists():
        raise FileExistsError(output)
    split_plan = None
    if split_plan_path is not None:
        split_plan_path = resolve_path(split_plan_path)
        split_plan = json.loads(split_plan_path.read_text())
        for split in ("train", "test"):
            for suffix in ("json", "csv"):
                target = output.parent / f"{split}_scenes.{suffix}"
                if target.exists():
                    raise FileExistsError(target)
    index_path = batch_root / "metadata/executions.jsonl"
    tray_path = batch_root / "metadata/tray_manifest.json"
    summary_path = batch_root / "metadata/summary.json"
    tray = json.loads(tray_path.read_text())
    summary = json.loads(summary_path.read_text())
    _require(tray.get("layout") == "flat", "Expected the flat scene100 layout")
    _require(summary.get("batch_id") == tray["batch_id"]
             and summary.get("selection_complete") is True
             and summary.get("status") in ("completed", "completed_with_interruptions")
             and not summary.get("pending_search_ids") and not summary.get("pending_execution_keys"),
             "The source batch must have completed all planned slots")
    samples = tray["scene_samples"]
    scene_samples = {sample["scene_id"]: sample for sample in samples}
    _require(len(samples) == len(scene_samples) == 100, "Expected 100 frozen scenes")
    for sample in samples:
        _require(sample["sampling_version"] == 2 and sample["sampling_scope"] == "scene",
                 "Only shared-scene area sampling v2 is supported")
    scene_records = {}
    if split_plan is None:
        generator = np.random.Generator(np.random.PCG64(split_seed))
        scene_ids = generator.permutation(sorted(scene_samples)).tolist()
        splits = {"train": scene_ids[:80], "val": scene_ids[80:90], "test": scene_ids[90:]}
    else:
        _require(split_plan["batch_id"] == tray["batch_id"]
                 and split_plan["source_index_sha256"] == file_sha256(index_path)
                 and split_plan["tray_manifest_sha256"] == file_sha256(tray_path),
                 "Split plan does not match this source batch")
        splits = _fixed_scene_splits(tray["scenes"], split_plan)
        for scene in tray["scenes"]:
            sample = scene["tray_sampling"]
            _require(sample == scene_samples.get(sample["scene_id"])
                     and scene["condition_id"] == sample["source_condition"]["condition_id"],
                     "Labeled scene differs from frozen scene sample")
            scene_records[sample["scene_id"]] = {**scene, "executions": []}
    scene_split = {scene: split for split, scenes in splits.items() for scene in scenes}
    rows = [json.loads(line) for line in index_path.read_text().splitlines() if line.strip()]
    _require(len(rows) == summary["attempted_count"] == summary["discovered_execution_count"],
             "Source summary and execution count disagree")
    execution_ids, scene_keys, key_scenes = set(), {}, {}
    entries, train_states, train_actions = [], [], []
    for row in rows:
        execution_id = row["execution_id"]
        scene_id = row["tray_sampling"]["scene_id"]
        scene_key = row["scene_key"]
        _require(execution_id and execution_id not in execution_ids, "Duplicate execution_id")
        execution_ids.add(execution_id)
        _require(row["batch_id"] == tray["batch_id"], "Mixed batches in execution index")
        _require(scene_id in scene_samples and row["tray_sampling"] == scene_samples[scene_id],
                 f"{execution_id}: frozen scene mismatch")
        _require(scene_key and scene_keys.setdefault(scene_id, scene_key) == scene_key
                 and key_scenes.setdefault(scene_key, scene_id) == scene_id,
                 f"{execution_id}: scene_id/scene_key are not one-to-one")
        _require(row["status"] in ("success", "failed", "interrupted"), "Unknown status")
        if split_plan is not None:
            execution = {key: row[key] for key in (
                "execution_id", "candidate_id", "representative_id", "repeat_id",
                "status", "executed_steps", "trajectory_path")}
            execution["rgb_path"] = Path(row["trajectory_path"]).name if row["trajectory_path"] else None
            scene_records[scene_id]["executions"].append(execution)
            scene_records[scene_id]["scene_key"] = scene_key
        if row["status"] != "success":
            continue
        relative_path = Path(row["trajectory_path"])
        _require(relative_path.parts[:1] == ("raw",) and len(relative_path.parts) == 2
                 and relative_path.suffix == ".hdf5", "Expected flat raw/*.hdf5")
        source_path = batch_root / relative_path
        entry = {key: row[key] for key in ("execution_id", "batch_id", "scene_key")}
        entry.update(scene_id=scene_id, split=scene_split[scene_id],
                     raw_path=relative_path.as_posix(), rgb_path=relative_path.name,
                     num_steps=row["executed_steps"])
        with _h5py().File(source_path, "r") as file:
            qpos, actions, payload_hash = _read_trajectory(file, entry)
        entry.update(source_sha256=file_sha256(source_path), payload_sha256=payload_hash)
        entries.append(entry)
        if entry["split"] == "train":
            train_states.append(qpos[:, :8])
            train_actions.append(actions)
    _require(set(scene_keys) == set(scene_samples), "Incomplete scene coverage in index")
    _require(len({entry["rgb_path"] for entry in entries}) == len(entries), "Duplicate RGB path")
    _require(all(any(entry["split"] == split for entry in entries) for split in splits),
             "Each split must contain successful trajectories")
    states = np.concatenate(train_states).astype(np.float64)
    actions = np.concatenate(train_actions).astype(np.float64)
    statistics = {
        "state_min": states.min(axis=0).tolist(), "state_max": states.max(axis=0).tolist(),
        "action_min": actions.min(axis=0).tolist(), "action_max": actions.max(axis=0).tolist(),
        "state_count": len(states), "action_count": len(actions),
        "fit_split": "train", "state_representation": "qpos[:8]",
        "constant_dimensions": "zero normalized, inverse to training constant",
    }
    normalizer = PickCubeNormalization(statistics)
    statistics["state_mean"] = fill_state(normalizer.normalize(states.mean(axis=0), "state")).tolist()
    camera_path = batch_root / "metadata/code/visual_camera_config.json"
    camera_config = json.loads(camera_path.read_text())
    successful_scenes = {entry["scene_id"] for entry in entries}
    manifest = {
        "version": 1 if split_plan is None else 2,
        "dataset_name": DATASET_NAME, "batch_id": tray["batch_id"],
        "source_batch_root": str(batch_root), "source_index_sha256": file_sha256(index_path),
        "source_summary_sha256": file_sha256(summary_path),
        "tray_manifest_sha256": file_sha256(tray_path),
        "split_seed": split_seed if split_plan is None else None,
        "splits": splits, "scene_keys": scene_keys, "instruction": INSTRUCTION,
        "camera_slots": CAMERA_SLOTS, "camera_config": camera_config,
        "action_chunk_size": ACTION_CHUNK_SIZE, "img_history_size": IMG_HISTORY_SIZE,
        "control_frequency_hz": CONTROL_FREQUENCY, "state_indices": STATE_INDICES,
        "sampling": SAMPLING_POLICY, "normalization": statistics,
        "summary": {"attempts": len(rows), "statuses": dict(Counter(row["status"] for row in rows)),
                    "episodes": dict(Counter(entry["split"] for entry in entries)),
                    "sampleable_scenes": {
                        split: sum(scene in successful_scenes for scene in scenes)
                        for split, scenes in splits.items()},
                    "scenes_without_success": {
                        split: [scene for scene in scenes if scene not in successful_scenes]
                        for split, scenes in splits.items()},
                    "rgb_validated": False},
        "episodes": sorted(entries, key=lambda entry: entry["execution_id"]),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    if split_plan is not None:
        for record in scene_records.values():
            record["executions"].sort(key=lambda execution: execution["execution_id"])
        manifest.update(split_plan=split_plan, split_plan_sha256=file_sha256(split_plan_path),
                        training_validation=False,
                        scene_records=sorted(scene_records.values(), key=lambda record: record["label"]))
        _write_scene_lists(manifest, output.parent)
    with output.open("x") as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return manifest


class HDF5PickCubeDataset:
    def __init__(self, manifest_path, rgb_root, split="train", language_path=None,
                 sampling_seed=None, sampling_rank=0, *, source_root=None):
        self.manifest_path = resolve_path(manifest_path)
        self.rgb_root = resolve_path(rgb_root) if rgb_root is not None else None
        self.language_path = resolve_path(language_path) if language_path is not None else None
        self.manifest = json.loads(self.manifest_path.read_text())
        self.manifest_sha256 = file_sha256(self.manifest_path)
        manifest = self.manifest
        self.source_root = resolve_path(source_root if source_root is not None else manifest["source_batch_root"])
        air_goal = manifest["version"] == 3 and manifest["dataset_name"] == AIR_GOAL_DATASET_NAME
        _require(air_goal or (manifest["version"] in (1, 2) and manifest["dataset_name"] == DATASET_NAME),
                 "Unsupported dataset manifest")
        _require(manifest.get("sampling") == SAMPLING_POLICY,
                 "Incompatible sampling policy; regenerate the manifest with prepare to a new path")
        _require(manifest["action_chunk_size"] == ACTION_CHUNK_SIZE
                 and manifest["img_history_size"] == IMG_HISTORY_SIZE
                 and manifest["state_indices"] == STATE_INDICES
                 and manifest["camera_slots"] == CAMERA_SLOTS
                 and manifest["control_frequency_hz"] == CONTROL_FREQUENCY
                 and manifest["instruction"] == (AIR_GOAL_INSTRUCTION if air_goal else INSTRUCTION),
                 "Incompatible baseline data contract")
        _require(split in manifest["splits"], f"Split {split!r} is not present in this manifest")
        expected_counts = {"train": 80, "val": 10, "test": 10}
        if air_goal:
            from data.air_goal_dataset import validate_manifest
            validate_manifest(manifest)
            expected_counts = manifest["scene_counts"]
        if manifest["version"] == 2:
            plan = manifest["split_plan"]
            _require(plan["batch_id"] == manifest["batch_id"]
                     and plan["source_index_sha256"] == manifest["source_index_sha256"]
                     and plan["tray_manifest_sha256"] == manifest["tray_manifest_sha256"]
                     and manifest.get("training_validation") is False
                     and manifest.get("split_seed") is None, "Incompatible fixed split provenance")
            _require(_fixed_scene_splits(manifest["scene_records"], plan) == manifest["splits"],
                     "Scene membership differs from the frozen fixed split")
            _require(all(record["scene_key"] == manifest["scene_keys"][record["tray_sampling"]["scene_id"]]
                         for record in manifest["scene_records"]), "Scene catalog fingerprint mismatch")
            expected_counts = plan["scene_counts"]
        all_scenes = [scene for scenes in manifest["splits"].values() for scene in scenes]
        expected_total = sum(expected_counts.values()) if air_goal else 100
        _require(len(all_scenes) == len(set(all_scenes)) == expected_total
                 and {key: len(value) for key, value in manifest["splits"].items()}
                 == expected_counts, "Invalid scene splits")
        all_entries = manifest["episodes"]
        _require(len({entry["execution_id"] for entry in all_entries}) == len(all_entries),
                 "Duplicate execution in manifest")
        _require(len(set(manifest["scene_keys"].values())) == expected_total
                 and set(manifest["scene_keys"]) == set(all_scenes),
                 "Scene fingerprints are not one-to-one")
        for entry in all_entries:
            _require(entry["scene_id"] in manifest["splits"][entry["split"]]
                     and entry["scene_key"] == manifest["scene_keys"][entry["scene_id"]],
                     "Episode crosses its frozen scene split")
            if air_goal:
                from data.air_goal_dataset import safe_path
                safe_path(self.source_root, entry["raw_path"])
                if self.rgb_root is not None:
                    safe_path(self.rgb_root, entry["rgb_path"])
            else:
                _require(Path(entry["rgb_path"]).name == entry["rgb_path"]
                         and entry["rgb_path"].endswith(".hdf5"), "Invalid flat RGB path")
        _require(manifest["normalization"]["fit_split"] == "train", "Non-train statistics")
        self.normalizer = PickCubeNormalization(manifest["normalization"])
        self.entries = [entry for entry in all_entries if entry["split"] == split]
        _require(bool(self.entries), f"No successful trajectories in {split}")
        self.split = split
        _require(isinstance(sampling_rank, (int, np.integer)) and sampling_rank >= 0,
                 "Sampling rank must be a nonnegative global process index")
        if sampling_seed is None:
            sampling_seed = int.from_bytes(os.urandom(8), "little")
        _require(isinstance(sampling_seed, (int, np.integer)) and sampling_seed >= 0,
                 "Sampling seed must be a nonnegative integer")
        self.sampling_seed = int(sampling_seed)
        self.sampling_rank = int(sampling_rank)
        self._sampling_rng = None
        self._sampling_rng_context = None
        _require(all(entry["num_steps"] > 0 for entry in self.entries), "Empty episode")
        scene_counts = Counter(entry["scene_id"] for entry in self.entries)
        self.episode_sample_weights = np.asarray(
            [1 / scene_counts[entry["scene_id"]] for entry in self.entries], dtype=np.float64)
        self.episode_sample_weights /= self.episode_sample_weights.sum()
        for entry in self.entries:
            path = (self.rgb_root / entry["rgb_path"] if self.rgb_root is not None
                    else self.source_root / entry["raw_path"])
            if not path.is_file():
                raise FileNotFoundError(path)
        self.language_artifact = None
        self.language_sha256 = None
        if self.language_path is not None:
            self.language_artifact = self._load_language()
            self.language_sha256 = file_sha256(self.language_path)

    def _load_language(self):
        import torch

        artifact = torch.load(self.language_path, map_location="cpu", weights_only=True)
        _require(artifact["instruction"] == self.manifest.get("instruction", INSTRUCTION)
                 and artifact["model"] == "google/t5-v1_1-xxl", "Language identity mismatch")
        for key in ("embeddings", "empty_embeddings"):
            values = artifact[key]
            _require(isinstance(values, torch.Tensor) and values.ndim == 2
                     and 0 < values.shape[0] <= 1024 and values.shape[1] == 4096
                     and values.is_floating_point() and torch.isfinite(values).all(),
                     f"Invalid language {key}")
        return artifact

    def __len__(self):
        return len(self.entries)

    def _get_sampling_rng(self):
        from torch.utils.data import get_worker_info

        worker = get_worker_info()
        worker_slot = worker.id + 1 if worker is not None else 0
        worker_seed = worker.seed if worker is not None else 0
        context = (os.getpid(), worker_slot, worker_seed)
        if self._sampling_rng_context != context:
            split_id = ("train", "val", "test").index(self.split)
            seed = np.random.SeedSequence(
                [self.sampling_seed, worker_seed],
                spawn_key=(self.sampling_rank, split_id, worker_slot))
            self._sampling_rng = np.random.Generator(np.random.PCG64(seed))
            self._sampling_rng_context = context
        return self._sampling_rng

    def get_item(self, index=None, state_only=False, step_id=None):
        _require(self.rgb_root is not None, "get_item requires RGB; raw-only mode uses get_demonstration")
        if index is None:
            index = self._get_sampling_rng().choice(len(self.entries), p=self.episode_sample_weights)
        entry = self.entries[index]
        num_steps = entry["num_steps"]
        if step_id is None:
            step_id = int(self._get_sampling_rng().integers(num_steps))
        _require(0 <= step_id < num_steps, "Terminal state has no next action")
        with _h5py().File(self.rgb_root / entry["rgb_path"], "r") as file:
            qpos, raw_actions, _ = _read_trajectory(file, entry)
            states = self.normalizer.encode_state(qpos)
            actions = fill_state(self.normalizer.normalize(raw_actions, "action"))
            if state_only:
                return {"state": states, "action": actions}
            _validate_images(file, entry, self.manifest["camera_config"])
            sample = self._sample(file, entry, step_id, states, actions, with_images=True)
        return sample

    def _sample(self, file, entry, step_id, states, actions, *, with_images):
        action_chunk = actions[step_id:step_id + ACTION_CHUNK_SIZE]
        if len(action_chunk) < ACTION_CHUNK_SIZE:
            action_chunk = np.concatenate((action_chunk, np.repeat(
                action_chunk[-1:], ACTION_CHUNK_SIZE - len(action_chunk), axis=0)))
        sample = {
            "meta": {"dataset_name": self.manifest.get("dataset_name", DATASET_NAME), "#steps": entry["num_steps"], "step_id": step_id,
                     "instruction": self.manifest.get("instruction", INSTRUCTION), "execution_id": entry["execution_id"],
                     "scene_id": entry["scene_id"], "scene_key": entry["scene_key"], "split": self.split},
            "state": states[step_id:step_id + 1], "actions": action_chunk,
            "state_std": states.std(axis=0), "state_mean": states.mean(axis=0),
            "state_norm": np.sqrt(np.mean(states ** 2, axis=0)),
            "state_indicator": fill_state(np.ones(8)),
        }
        if with_images:
            sample.update(_image_history(file, step_id))
        return sample

    def get_demonstration(self, index, step_ids, *, cache=None, rgb_root=None, posterior_num_frames=None):
        """Return native Q, initial-only c0 and Baseline-compatible chunks.

        posterior_num_frames is reserved; only None is supported while resampling is disabled.
        """
        from data.body_style_cache import cache_identity

        _require(posterior_num_frames is None,
                 "Posterior resampling is disabled; posterior_num_frames must be None")
        _require(self.manifest["version"] in (2, 3) and self.split == "train",
                 "Body Style requires a frozen version=2/3 train split")
        _require(isinstance(index, (int, np.integer)) and not isinstance(index, (bool, np.bool_))
                 and 0 <= index < len(self.entries), "Invalid demonstration index")
        entry = self.entries[index]
        steps = np.asarray(step_ids)
        _require(steps.ndim == 1 and len(steps) > 0 and steps.dtype.kind in "iu"
                 and np.all((steps >= 0) & (steps < entry["num_steps"])),
                 "step_ids must be nonempty integer action indices in 0..T-1")
        identity = {"cache_id": cache_identity(entry), "cache_index": None}
        if cache is not None:
            identity = cache.identify(entry)
        image_root = resolve_path(rgb_root) if rgb_root is not None else self.rgb_root
        with_images = image_root is not None
        path = image_root / entry["rgb_path"] if with_images else self.source_root / entry["raw_path"]
        if with_images and self.manifest["version"] == 3:
            from data.air_goal_dataset import safe_path
            path = safe_path(image_root, entry["rgb_path"])
        if not with_images:
            if self.manifest["version"] == 3:
                from data.air_goal_dataset import safe_path
                safe_path(self.source_root, entry["raw_path"])
            else:
                _require(path.resolve().parent == (self.source_root / "raw").resolve(), "Unsafe raw trajectory path")
            _require(file_sha256(path) == entry["source_sha256"], f"{path}: raw source hash mismatch")
        with _h5py().File(path, "r") as file:
            qpos, raw_actions, _ = _read_trajectory(file, entry)
            times = _dense(file, "time/state")
            states = self.normalizer.encode_state(qpos)
            actions = fill_state(self.normalizer.normalize(raw_actions, "action"))
            if with_images:
                _validate_images(file, entry, self.manifest["camera_config"])
            goal = np.asarray(file["observations/goal"][0])
            _require(goal.shape == (3,) and np.isfinite(goal).all(), "Invalid initial goal")
            meta = {"execution_id": entry["execution_id"], "batch_id": entry["batch_id"],
                    "scene_id": entry["scene_id"], "scene_key": entry["scene_key"],
                    "split": self.split, **identity}
            initial = {"meta": {**meta, "state_index": 0}, "state": states[:1].copy(),
                       "joint_state": qpos[0].copy(), "goal": goal.copy(), "time": float(times[0]),
                       "instruction": self.manifest.get("instruction", INSTRUCTION), "state_indicator": fill_state(np.ones(8))}
            if with_images:
                initial.update(_image_history(file, 0))
            chunks = [self._sample(file, entry, int(step), states, actions, with_images=with_images)
                      for step in steps]
            for chunk in chunks:
                chunk["meta"].update(meta)
        return {"meta": meta, "joint_trajectory": qpos[:, :7].copy(), "state_times": times,
                "initial": initial, "chunks": chunks, "step_ids": steps.astype(np.int64),
                "chunk_to_demo": np.zeros(len(steps), dtype=np.int64), "visual_available": with_images}

    def save_data_contract(self, output_dir):
        output_dir = Path(output_dir) / "data_contract"
        output_dir.mkdir(parents=True, exist_ok=True)
        sources = {"manifest.json": (self.manifest_path, self.manifest_sha256)}
        if self.language_path is not None:
            sources["language.pt"] = (self.language_path, self.language_sha256)
        for name, (source, expected_hash) in sources.items():
            _require(file_sha256(source) == expected_hash, f"Data contract changed after loading: {source}")
            target = output_dir / name
            if target.exists():
                _require(file_sha256(target) == expected_hash,
                         f"Refusing to replace incompatible data contract: {target}")
            else:
                shutil.copyfile(source, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--batch-root", required=True)
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--split-seed", type=int, default=20261015)
    prepare.add_argument("--split-plan")
    validate = commands.add_parser("validate")
    validate.add_argument("--manifest", required=True)
    validate.add_argument("--rgb-root", required=True)
    arguments = parser.parse_args()
    if arguments.command == "prepare":
        manifest = prepare_manifest(arguments.batch_root, arguments.output, arguments.split_seed,
                                    arguments.split_plan)
        print(json.dumps(manifest["summary"], indent=2))
    else:
        counts = {}
        manifest = json.loads(resolve_path(arguments.manifest).read_text())
        for split in manifest["splits"]:
            dataset = HDF5PickCubeDataset(arguments.manifest, arguments.rgb_root, split)
            for index, entry in enumerate(dataset.entries):
                dataset.get_item(index=index, step_id=0)
                dataset.get_item(index=index, step_id=entry["num_steps"] - 1)
                with _h5py().File(dataset.rgb_root / entry["rgb_path"], "r") as file:
                    for camera in CAMERA_SLOTS.values():
                        file[f"observations/images/{camera}"][-1]
            counts[split] = len(dataset)
        print(json.dumps({"validated_episodes": counts, "rgb_check": "schema and boundary frames"}))


if __name__ == "__main__":
    main()
