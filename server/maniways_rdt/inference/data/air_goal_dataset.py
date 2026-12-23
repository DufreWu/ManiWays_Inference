"""Prepare frozen air-goal A/B whitelists for the shared PickCube trainer.

No collection, rendering, inferred directory inventory or B neighbor pairing.
See docs/rdt170m_training_spec.md#air-goal-data-entry.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np

from data.hdf5_pickcube_dataset import (
    ACTION_CHUNK_SIZE, AIR_GOAL_DATASET_NAME, AIR_GOAL_INSTRUCTION, CAMERA_SLOTS,
    CONTROL_FREQUENCY, IMG_HISTORY_SIZE, SAMPLING_POLICY, STATE_INDICES,
    HDF5PickCubeDataset, PickCubeNormalization, _read_trajectory, _require,
    file_sha256, fill_state, resolve_path, _h5py,
)

# Historical collection identity, also imported by the original evaluation task.
# Training accepts the camera selected for its actual RGB export.
CAMERA_SHA256 = "191aa2f307d4f1937bb09745283d50cf7625822bef9217c41339145a69fd9ed9"


def safe_path(root, relative):
    path = Path(relative)
    _require(not path.is_absolute() and bool(path.parts) and ".." not in path.parts,
             f"Unsafe relative data path: {relative}")
    root = resolve_path(root)
    result = (root / path).resolve()
    _require(result.is_relative_to(root), f"Data path escapes root: {relative}")
    return result


def _write(path, value):
    path = resolve_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _group(path, expected=None):
    path = resolve_path(path)
    value = json.loads(path.read_text())
    group = value.get("group")
    _require(value.get("version") == 1 and value.get("status") == "collection_completed"
             and group in ("A", "B", "test") and (expected is None or group == expected)
             and value.get("training") is (group != "test"),
             "Require a completed A/B training or shared test whitelist; B_reference is not training data")
    scenes, rows = value["scenes"], value["records"]
    _require(len(scenes) == value["actual_scene_count"] > 0
             and len(rows) == value["qualified_whitelist_count"] > 0,
             "Whitelist counts disagree")
    catalog = {scene["scene_id"]: scene["scene"] for scene in scenes}
    _require(len(catalog) == len(scenes), "Duplicate scene in collection whitelist")
    for scene_id, scene in catalog.items():
        _require(scene.get("id") == scene_id and scene.get("group") == group,
                 "Collection scene identity mismatch")
        cube, goal = np.asarray(scene["cube_xy"]), np.asarray(scene["goal_xyz"])
        _require(cube.shape == (2,) and goal.shape == (3,)
                 and np.isfinite(cube).all() and np.isfinite(goal).all(), "Invalid scene coordinates")
    files = {}
    for layout in value["raw_layouts"]:
        for item in layout["files"]:
            relative = (Path(layout["source_relative"]) / item["path"]).as_posix()
            _require(relative not in files or files[relative] == item["sha256"], "Conflicting raw inventory")
            files[relative] = item["sha256"]
    ids, paths = set(), set()
    for row in rows:
        _require(row["scene_id"] in catalog and row.get("group") == group
                 and row.get("status") == "success" and row.get("quality_pass") is True
                 and row.get("native_success") is True, "Nonqualified execution in whitelist")
        _require(row["execution_id"] not in ids and row["source_relative"] not in paths,
                 "Duplicate execution or raw path in whitelist")
        ids.add(row["execution_id"])
        paths.add(row["source_relative"])
        _require(files.get(row["source_relative"]) == row["source_sha256"],
                 "Whitelist source differs from frozen raw inventory")
    _require({row["scene_id"] for row in rows} == set(catalog), "A published scene has no whitelisted demonstration")
    if group == "B":
        _require(Counter(row["scene_id"] for row in rows) == Counter({s: 1 for s in catalog}),
                 "B requires exactly one whitelisted demonstration per scene")
    return value, dict(path=str(path), sha256=file_sha256(path), group=group,
                       scene_count=len(scenes), episode_count=len(rows))


def _statistics(entries, root):
    states, actions = [], []
    for entry in entries:
        if entry["split"] != "train":
            continue
        path = safe_path(root, entry["raw_path"])
        _require(file_sha256(path) == entry["source_sha256"], f"Raw source hash mismatch: {path}")
        with _h5py().File(path, "r") as file:
            q, a, _ = _read_trajectory(file, entry)
        states.append(q[:, :8])
        actions.append(a)
    _require(bool(states), "No train whitelist data for statistics")
    states, actions = np.concatenate(states).astype(np.float64), np.concatenate(actions).astype(np.float64)
    result = dict(state_min=states.min(0).tolist(), state_max=states.max(0).tolist(),
                  action_min=actions.min(0).tolist(), action_max=actions.max(0).tolist(),
                  state_count=len(states), action_count=len(actions), fit_split="train",
                  state_representation="qpos[:8]",
                  constant_dimensions="zero normalized, inverse to training constant")
    normalizer = PickCubeNormalization(result)
    result["state_mean"] = fill_state(normalizer.normalize(states.mean(0), "state")).tolist()
    return result


def _apply_rgb_manifest(manifest, path):
    """Use the export's locators without changing trajectory membership or statistics."""
    path = resolve_path(path)
    exported = json.loads(path.read_text())
    _require(exported.get("schema_version") == 1 and exported.get("physics_steps") == 0
             and exported.get("camera_config_sha256") == manifest["camera_config_sha256"],
             "RGB export does not match the selected camera or state-only rendering contract")
    rows = exported["entries"]
    by_id = {row["source_identity"]["execution_id"]: row for row in rows}
    _require(len(by_id) == len(rows)
             and set(by_id) == {entry["execution_id"] for entry in manifest["episodes"]},
             "RGB export must cover exactly the existing train/test demonstrations")
    for entry in manifest["episodes"]:
        row = by_id[entry["execution_id"]]
        _require(row["source_sha256"] == entry["source_sha256"]
                 and row["states"] == entry["num_steps"] + 1
                 and row["group"] == entry["group"] and row["scene_id"] == entry["scene_id"]
                 and row["training"] is (entry["split"] == "train")
                 and all(row["source_identity"][key] == entry[key]
                         for key in ("execution_id", "batch_id", "scene_key")),
                 "RGB export trajectory/source/split mismatch")
        safe_path(path.parent, row["output"])
        entry["rgb_path"] = row["output"]
        entry["camera_config_sha256"] = manifest["camera_config_sha256"]
        if exported.get("camera_version"):
            entry["rgb_camera_version"] = exported["camera_version"]
        else:
            entry.pop("rgb_camera_version", None)
    manifest["rgb_export"] = dict(path=str(path), sha256=file_sha256(path),
                                  camera_version=exported.get("camera_version"))
    manifest["summary"]["rgb_validated"] = False


def prepare(train_manifest, test_manifest, source_root, camera_config, output, a_manifest=None,
            *, reuse_manifest=None, rgb_manifest=None):
    output, camera_config = map(resolve_path, (output, camera_config))
    _require(not output.exists(), f"Output already exists: {output}")
    camera = json.loads(camera_config.read_text())
    camera_sha256 = file_sha256(camera_config)
    if reuse_manifest is not None:
        _require(train_manifest is None and test_manifest is None and a_manifest is None
                 and rgb_manifest is not None,
                 "--reuse-manifest requires --rgb-manifest, without new collection whitelists")
        manifest = json.loads(resolve_path(reuse_manifest).read_text())
        validate_manifest(manifest)
        if source_root is not None:
            manifest["source_batch_root"] = str(resolve_path(source_root))
        manifest.update(camera_config=camera, camera_config_sha256=camera_sha256)
        _apply_rgb_manifest(manifest, rgb_manifest)
        validate_manifest(manifest)
        _write(output, manifest)
        return manifest
    _require(all(value is not None for value in (train_manifest, test_manifest, source_root)),
             "Initial preparation requires --train-manifest, --test-manifest and --source-root")
    source_root = resolve_path(source_root)
    train, train_origin = _group(train_manifest)
    test, test_origin = _group(test_manifest, "test")
    _require(train["group"] in ("A", "B"), "Training requires A or B, not test")
    quota = None
    if train["group"] == "B":
        _require(a_manifest is not None, "B requires --a-manifest to verify the completed A quota")
        a, quota = _group(a_manifest, "A")
        _require(len(a["records"]) == len(train["records"]), "B whitelist must match the actual completed A count")
    entries, catalog, scene_keys = [], [], {}
    origins = {"train": train_origin, "test": test_origin}
    for split, group in (("train", train), ("test", test)):
        scenes = {s["scene_id"]: s["scene"] for s in group["scenes"]}
        for scene_id, scene in scenes.items():
            catalog.append(dict(scene_id=scene_id, split=split, scene=scene))
        for row in group["records"]:
            entry = {key: row[key] for key in ("execution_id", "batch_id", "scene_key", "scene_id", "source_sha256", "group")}
            entry.update(dataset_name=AIR_GOAL_DATASET_NAME, split=split,
                         collection_scene=scenes[row["scene_id"]], camera_config_sha256=camera_sha256,
                         raw_path=row["source_relative"], rgb_path=f"{group['group']}/{row['rgb_relative']}",
                         num_steps=row["executed_steps"])
            path = safe_path(source_root, entry["raw_path"])
            safe_path(source_root, entry["rgb_path"])
            _require(file_sha256(path) == entry["source_sha256"], f"Raw source hash mismatch: {path}")
            with _h5py().File(path, "r") as file:
                _, _, entry["payload_sha256"] = _read_trajectory(file, entry)
                _require(np.allclose(file["observations/goal"][0], entry["collection_scene"]["goal_xyz"], rtol=0, atol=1e-6)
                         and np.allclose(file["observations/object_pose"][0, :2], entry["collection_scene"]["cube_xy"], rtol=0, atol=1e-6),
                         "Raw initial layout differs from collection whitelist")
            _require(scene_keys.setdefault(entry["scene_id"], entry["scene_key"]) == entry["scene_key"],
                     "Mixed physical scene keys within one scene")
            entries.append(entry)
    manifest = dict(version=3, dataset_name=AIR_GOAL_DATASET_NAME, instruction=AIR_GOAL_INSTRUCTION,
                    source_batch_root=str(source_root), training_group=train["group"],
                    collection_manifests=origins, a_quota=quota, training_validation=False,
                    splits={split: sorted(r["scene_id"] for r in catalog if r["split"] == split)
                            for split in ("train", "test")},
                    scene_counts={"train": len(train["scenes"]), "test": len(test["scenes"])},
                    scene_records=catalog, scene_keys=scene_keys, camera_config=camera,
                    camera_config_sha256=camera_sha256, camera_slots=CAMERA_SLOTS,
                    action_chunk_size=ACTION_CHUNK_SIZE, img_history_size=IMG_HISTORY_SIZE,
                    control_frequency_hz=CONTROL_FREQUENCY, state_indices=STATE_INDICES,
                    sampling=SAMPLING_POLICY, episodes=sorted(entries, key=lambda e: e["execution_id"]),
                    summary=dict(episodes={"train": len(train["records"]), "test": len(test["records"])},
                                 rgb_validated=False, b_neighbor_pairing="not_implemented"))
    if rgb_manifest is not None:
        _apply_rgb_manifest(manifest, rgb_manifest)
    validate_manifest(manifest)
    manifest["normalization"] = _statistics(manifest["episodes"], source_root)
    _write(output, manifest)
    return manifest


def validate_manifest(manifest):
    _require(manifest.get("version") == 3 and manifest.get("dataset_name") == AIR_GOAL_DATASET_NAME
             and manifest.get("instruction") == AIR_GOAL_INSTRUCTION
             and manifest.get("training_group") in ("A", "B")
             and manifest.get("training_validation") is False
             and isinstance(manifest.get("camera_config"), dict),
             "Invalid air-goal manifest contract")
    _require(set(manifest["splits"]) == {"train", "test"}, "Air-goal requires train and test splits")
    scenes, layouts, keys = {}, {}, set()
    for row in manifest["scene_records"]:
        scene_id, split, scene = row["scene_id"], row["split"], row["scene"]
        _require(scene_id not in scenes and scene_id in manifest["splits"][split]
                 and scene["group"] == (manifest["training_group"] if split == "train" else "test"),
                 "Duplicate or cross-split scene")
        layout = tuple(scene["cube_xy"]) + tuple(scene["goal_xyz"])
        _require(layout not in layouts, "Duplicate physical layout across scenes/splits")
        layouts[layout] = scene_id
        scenes[scene_id] = row
        key = manifest["scene_keys"][scene_id]
        _require(key not in keys, "Repeated physical scene key")
        keys.add(key)
    _require(set(scenes) == {s for rows in manifest["splits"].values() for s in rows}, "Incomplete scene catalog")
    ids, raw_paths, rgb_paths = set(), set(), set()
    for entry in manifest["episodes"]:
        row = scenes[entry["scene_id"]]
        group = manifest["training_group"] if entry["split"] == "train" else "test"
        _require(entry["dataset_name"] == AIR_GOAL_DATASET_NAME and entry["group"] == group
                 and entry["split"] == row["split"] and entry["collection_scene"] == row["scene"]
                 and entry["scene_key"] == manifest["scene_keys"][entry["scene_id"]]
                 and entry["camera_config_sha256"] == manifest["camera_config_sha256"],
                 "Whitelist entry crosses task/group/scene contract")
        _require(entry["num_steps"] > 0 and entry["raw_path"].endswith(".hdf5")
                 and entry["rgb_path"].endswith(".hdf5"),
                 "Invalid trajectory path or length")
        for field, seen in (("execution_id", ids), ("raw_path", raw_paths), ("rgb_path", rgb_paths)):
            _require(entry[field] not in seen, f"Duplicate {field}")
            seen.add(entry[field])
    for split in ("train", "test"):
        source = manifest["collection_manifests"][split]
        _require(source["group"] == (manifest["training_group"] if split == "train" else "test")
                 and source["episode_count"] == sum(e["split"] == split for e in manifest["episodes"])
                 and source["scene_count"] == len(manifest["splits"][split]) == manifest["scene_counts"][split],
                 "Frozen whitelist counts or group disagree")
    _require({entry["scene_id"] for entry in manifest["episodes"]} == set(scenes),
             "A manifest scene has no whitelisted demonstration")
    if manifest["training_group"] == "B":
        count = manifest["collection_manifests"]["train"]["episode_count"]
        _require(manifest["a_quota"]["group"] == "A" and manifest["a_quota"]["episode_count"] == count
                 and Counter(e["scene_id"] for e in manifest["episodes"] if e["split"] == "train")
                 == Counter({s: 1 for s in manifest["splits"]["train"]}), "Invalid B quota or per-scene count")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    for name in ("camera-config", "output"):
        prep.add_argument(f"--{name}", required=True)
    for name in ("train-manifest", "test-manifest", "source-root", "reuse-manifest", "rgb-manifest"):
        prep.add_argument(f"--{name}")
    prep.add_argument("--a-manifest")
    stats = commands.add_parser("stats")
    stats.add_argument("--manifest", required=True)
    stats.add_argument("--source-root")
    stats.add_argument("--output", required=True)
    val = commands.add_parser("validate")
    val.add_argument("--manifest", required=True)
    val.add_argument("--rgb-root", required=True)
    val.add_argument("--split", choices=("train", "test"), required=True)
    val.add_argument("--language")
    val.add_argument("--output", required=True)
    args = parser.parse_args()
    started, utc = time.perf_counter(), datetime.now(timezone.utc).isoformat()
    if args.command == "prepare":
        result = prepare(args.train_manifest, args.test_manifest, args.source_root, args.camera_config,
                         args.output, args.a_manifest, reuse_manifest=args.reuse_manifest,
                         rgb_manifest=args.rgb_manifest)
        print(json.dumps(dict(status="completed", command="prepare", start_utc=utc,
                              end_utc=datetime.now(timezone.utc).isoformat(),
                              elapsed_wall_s=time.perf_counter()-started, cpu_workers=1, gpus=0,
                              manifest_sha256=file_sha256(resolve_path(args.output)), **result["summary"])))
        return
    manifest = json.loads(resolve_path(args.manifest).read_text())
    validate_manifest(manifest)
    report = dict(start_utc=utc, manifest_sha256=file_sha256(resolve_path(args.manifest)),
                  command=args.command, status="completed", cpu_workers=1, gpus=0)
    if args.command == "stats":
        calculated = _statistics(manifest["episodes"], args.source_root or manifest["source_batch_root"])
        _require(calculated == manifest["normalization"], "Recomputed train statistics differ from manifest")
        report.update(normalization=calculated, matches_manifest=True)
    else:
        dataset = HDF5PickCubeDataset(args.manifest, args.rgb_root, args.split, args.language)
        rows = []
        for i, entry in enumerate(dataset.entries):
            dataset.get_item(index=i, step_id=0)
            dataset.get_item(index=i, step_id=entry["num_steps"] - 1)
            with _h5py().File(dataset.rgb_root / entry["rgb_path"], "r") as file:
                for camera in CAMERA_SLOTS.values():
                    file[f"observations/images/{camera}"][-1]
            rows.append(entry["execution_id"])
        report.update(split=args.split, validated_episodes=len(rows), execution_ids=rows,
                      rgb_check="schema, source, time alignment and boundary frames; not every RGB pixel")
    report.update(end_utc=datetime.now(timezone.utc).isoformat(), elapsed_wall_s=time.perf_counter()-started)
    _write(args.output, report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("normalization", "execution_ids")}))


if __name__ == "__main__":
    main()
