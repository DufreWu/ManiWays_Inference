"""Checkpoint-bound PickCube inference; see docs/rdt170m_evaluation_spec.md."""

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import select
import subprocess
import sys
import tempfile
import time

import numpy as np

from eval_sim.pickcube_random import ActionSampler, PriorSampler, prior_seed_for, validate_action_seed, validate_prior_seed

from data.hdf5_pickcube_dataset import (
    AIR_GOAL_INSTRUCTION, CAMERA_SLOTS, CONTROL_FREQUENCY, INSTRUCTION, STATE_INDICES,
    PickCubeNormalization, _fixed_scene_splits, file_sha256,
)


CAMERAS = tuple(CAMERA_SLOTS.values())
VISION_FILES = ("config.json", "preprocessor_config.json", "model.safetensors")


def resolve_precision(device, precision="fp32"):
    import torch
    device = torch.device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Only CPU and CUDA inference are supported")
    if precision not in ("auto", "bf16", "fp32"):
        raise ValueError("precision must be auto, bf16 or fp32")
    resolved = "fp32" if precision == "auto" else precision
    if device.type == "cpu" and resolved != "fp32":
        raise ValueError("CPU inference requires fp32 precision")
    return resolved


@contextmanager
def inference_context(device, precision):
    """Apply FP32 to the entire forecast, restoring shared backend flags afterwards."""
    import torch
    device = torch.device(device)
    precision = resolve_precision(device, precision)
    disable_tf32 = device.type == "cuda" and precision == "fp32"
    matmul_precision = torch.get_float32_matmul_precision()
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        if disable_tf32:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        with torch.inference_mode(), torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
            yield
    finally:
        if disable_tf32:
            torch.set_float32_matmul_precision(matmul_precision)
            torch.backends.cudnn.allow_tf32 = cudnn_tf32


class InvalidPrediction(ValueError):
    """Retain model output rejected before it can reach the rollout recorder."""

    def __init__(self, message, prediction, representation):
        super().__init__(message)
        self.prediction = np.asarray(prediction).copy()
        self.representation = representation


def read_manifest(path):
    manifest = json.loads(Path(path).read_text())
    if manifest.get("dataset_name") == "maniways_air_goal_real":
        records = manifest.get("records")
        normalization = manifest.get("normalization")
        if (manifest.get("instruction") != AIR_GOAL_INSTRUCTION
                or manifest.get("training_validation") is not False
                or not isinstance(manifest.get("batch"), str)
                or not isinstance(manifest.get("real_split"), str)
                or not isinstance(records, dict) or not records
                or not isinstance(normalization, dict)
                or normalization.get("fit_split") != "train"):
            raise ValueError("Unsupported ManiWays real-data evaluation contract")
        for key, record in records.items():
            if (not isinstance(key, str) or not key or not isinstance(record, dict)
                    or not isinstance(record.get("path"), str) or not record["path"]
                    or type(record.get("actions")) is not int or record["actions"] <= 0
                    or not isinstance(record.get("sha256"), str)
                    or len(record["sha256"]) != 64):
                raise ValueError("Invalid ManiWays real-data trajectory record")
        PickCubeNormalization(normalization)
        compatible = dict(manifest)
        compatible.update(
            action_chunk_size=64,
            img_history_size=2,
            control_frequency_hz=20,
            state_indices=STATE_INDICES,
            camera_slots=CAMERA_SLOTS,
            camera_config={"height": 384, "width": 384, "schema_version": 1},
        )
        return compatible
    if manifest.get("version") == 3 and manifest.get("dataset_name") == "pickcube_air_goal":
        from data.air_goal_dataset import validate_manifest
        validate_manifest(manifest)
        expected = dict(action_chunk_size=64, img_history_size=2, control_frequency_hz=20,
                        state_indices=STATE_INDICES, camera_slots=CAMERA_SLOTS)
        if (any(manifest.get(key) != value for key, value in expected.items())
                or manifest["normalization"].get("fit_split") != "train"
                or (manifest["camera_config"]["height"], manifest["camera_config"]["width"]) != (384, 384)):
            raise ValueError("Unsupported air-goal evaluation contract")
        PickCubeNormalization(manifest["normalization"])
        return manifest
    expected = dict(version=2, dataset_name="pickcube_to_tray", action_chunk_size=64,
                    img_history_size=2, control_frequency_hz=20, state_indices=STATE_INDICES,
                    camera_slots=CAMERA_SLOTS, instruction=INSTRUCTION, training_validation=False)
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError("Unsupported PickCube evaluation contract")
    plan = manifest["split_plan"]
    if (plan["batch_id"] != manifest["batch_id"]
            or plan["source_index_sha256"] != manifest["source_index_sha256"]
            or plan["tray_manifest_sha256"] != manifest["tray_manifest_sha256"]
            or _fixed_scene_splits(manifest["scene_records"], plan) != manifest["splits"]
            or manifest["normalization"]["fit_split"] != "train"):
        raise ValueError("Frozen split/provenance or train-only normalization mismatch")
    records = manifest["scene_records"]
    if any(r["scene_key"] != manifest["scene_keys"][r["tray_sampling"]["scene_id"]] for r in records):
        raise ValueError("Scene fingerprint mismatch")
    PickCubeNormalization(manifest["normalization"])
    return manifest


def image_history(previous, current, processor, *, native_size=(256, 256)):
    """Match training's t-1/t order and invalid-history mean image exactly."""
    from PIL import Image
    import torch

    if current is None:
        raise ValueError("Current RGB observations cannot be missing")
    background = np.full((processor.size["height"], processor.size["width"], 3),
                         [int(x * 255) for x in processor.image_mean], dtype=np.uint8)
    pixels = []
    for frame in (previous, current):
        if frame is not None and set(frame) != set(CAMERAS):
            raise ValueError("Expected exactly external, wrist, external_top")
        for camera in CAMERAS:
            rgb = background if frame is None else np.asarray(frame[camera])
            if frame is not None and (rgb.shape != (*native_size, 3) or rgb.dtype != np.uint8):
                raise ValueError(f"Invalid native RGB: {camera}")
            pixels.append(processor.preprocess(Image.fromarray(rgb), return_tensors="pt")["pixel_values"][0])
    return torch.stack(pixels)


def training_vision_provenance(checkpoint, saved, training_artifacts=None):
    """Read original launch evidence without requiring the vision weights locally."""
    checkpoint = Path(checkpoint).resolve()
    bundled = checkpoint / "data_contract" / "artifact_sha256.txt"
    records = ([Path(training_artifacts).resolve()] if training_artifacts is not None else
               [bundled] if bundled.is_file() else
               sorted((checkpoint.parent.parent / "attempts").glob("job-*/artifact_sha256.txt")))
    if not records:
        raise ValueError("Missing training provenance: provide the original --training-artifacts artifact_sha256.txt")
    training_path = Path(saved["arguments"]["pretrained_vision_encoder_name_or_path"])
    dataset = saved["config"]["dataset"]
    expected, sources = None, []
    for record in records:
        hashes = {}
        for line in record.read_text().splitlines():
            if not line.strip():
                continue
            match = re.fullmatch(r"([0-9a-fA-F]{64}) [ *](.+)", line)
            if match is None or match[2] in hashes:
                raise ValueError(f"Invalid or duplicate training artifact entry: {record}")
            hashes[match[2]] = match[1].lower()
        bindings = {}
        for key, name in (("manifest_path", "manifest.json"), ("language_path", "language.pt")):
            saved_path = dataset.get(key)
            digest = file_sha256(checkpoint / "data_contract" / name)
            if isinstance(saved_path, str) and re.fullmatch(r"\$\{[A-Za-z_][A-Za-z_0-9]*\}", saved_path):
                # Shared launches expand these variables before recording artifacts.
                # Bind the frozen bytes to that original record, never today's env.
                matches = [path for path, value in hashes.items() if value == digest]
                resolved = matches[0] if len(matches) == 1 else None
                bindings[key] = dict(saved=saved_path, recorded_path=resolved, sha256=digest)
            else:
                resolved = str(Path(saved_path)) if isinstance(saved_path, str) else None
            if resolved is None or hashes.get(resolved) != digest:
                raise ValueError(f"Training artifact contract mismatch: {name} in {record}")
        fingerprints = {name: hashes.get(str(training_path / name)) for name in VISION_FILES}
        if any(value is None for value in fingerprints.values()):
            raise ValueError(f"Training artifacts omit the saved SigLIP snapshot: {record}")
        if expected is not None and fingerprints != expected:
            raise ValueError("Training attempts disagree about SigLIP content; cannot identify one frozen encoder")
        expected = fingerprints
        sources.append(dict(path=str(record), sha256=file_sha256(record),
                            **({"dataset_bindings": bindings} if bindings else {})))
    return dict(training_vision_path=str(training_path), records=sources, expected_files_sha256=expected)


def verify_vision_provenance(checkpoint, saved, vision_path, training_artifacts=None):
    """Verify relocated encoder bytes against pre-existing training launch evidence."""
    vision_path = Path(vision_path).resolve()
    if not vision_path.is_dir() or any(not (vision_path / name).is_file() for name in VISION_FILES):
        raise ValueError("SigLIP requires a local snapshot with config, processor and model.safetensors")
    provenance = training_vision_provenance(checkpoint, saved, training_artifacts)
    expected = provenance["expected_files_sha256"]
    actual = {name: file_sha256(vision_path / name) for name in VISION_FILES}
    if actual != expected:
        changed = [name for name in VISION_FILES if actual[name] != expected[name]]
        raise ValueError(f"SigLIP differs from training: {', '.join(changed)}")
    return dict(version=1, verified=True, **provenance, actual_files_sha256=actual)


def _style_geometry_matches(index, manifest_path, calibration, *, policy_only=False):
    """Validate body geometry while allowing a policy-only dataset replacement."""
    if file_sha256(index) != calibration["cache_index_sha256"]:
        return False
    if policy_only:
        return manifest_path.is_file()
    index_manifest = json.loads(index.read_text()).get("manifest_sha256")
    expected = calibration.get("manifest_sha256")
    if expected is None:
        expected = index_manifest
    if expected != index_manifest:
        return False
    return file_sha256(manifest_path) == expected


class PickCubePosterior:
    """Load only a frozen complete-Q Posterior, without policy or vision models."""

    def __init__(self, checkpoint, *, weights="ema", device="cpu"):
        import inspect
        from types import SimpleNamespace
        import torch
        from safetensors import safe_open
        import yaml
        from models.body_style import JointPosterior

        checkpoint = Path(checkpoint).resolve()
        progress = json.loads((checkpoint / "training_state.json").read_text())
        if progress.get("version") != 1 or type(progress.get("global_step")) is not int:
            raise ValueError("Expected a completed training checkpoint")
        contract = checkpoint / "data_contract"
        self.manifest = read_manifest(contract / "manifest.json")
        saved = yaml.safe_load((contract / "training_config.yaml").read_text())
        style = saved["config"]["model"].get("body_style", {})
        if not style.get("enabled") or weights not in ("ema", "raw"):
            raise ValueError("A Style checkpoint and explicit EMA/raw weights are required")
        index = contract / "body_style_cache_index.json"
        if not _style_geometry_matches(
            index,
            contract / "manifest.json",
            style["calibration"],
            policy_only=(style.get("training_mode") == "policy_only"
                         and self.manifest.get("dataset_name") == "maniways_air_goal_real"),
        ):
            raise ValueError("Posterior geometry differs from the frozen training contract")
        for key in ("min", "max"):
            if style["posterior"].get(f"joint_{key}") != self.manifest["normalization"][f"state_{key}"][:7]:
                raise ValueError("Posterior joint bounds differ from frozen train normalization")
        self.device = torch.device(device)
        resolve_precision(self.device, "fp32")
        posterior = JointPosterior(latent_dim=style["latent_dim"], **style["posterior"])
        path = checkpoint / ("ema/model.safetensors" if weights == "ema" else "model.safetensors")
        with safe_open(path, framework="pt", device="cpu") as archive:
            parameters = {key[len("posterior."):]: archive.get_tensor(key)
                          for key in archive.keys() if key.startswith("posterior.")}
        posterior.load_state_dict(parameters, strict=True)
        posterior.to(self.device, dtype=torch.float32).eval().requires_grad_(False)
        self.model = SimpleNamespace(posterior=posterior)
        self.identity = dict(checkpoint=str(checkpoint), global_step=progress["global_step"], weights=weights,
            weights_sha256=file_sha256(path), contract_sha256={p.name:file_sha256(p) for p in
                (contract/"manifest.json", contract/"language.pt", contract/"training_config.yaml")},
            device=str(self.device), compute_dtype="torch.float32", posterior_only=True,
            model_parameters=sum(p.numel() for p in posterior.parameters()),
            body_style=dict(latent_dim=style["latent_dim"], encoder_type=style["posterior"]["encoder_type"],
                            cache_index_sha256=file_sha256(index)),
            inference_code_sha256={JointPosterior.__module__:file_sha256(Path(inspect.getfile(JointPosterior)))},
            torch=torch.__version__, draws=0, prediction_calls=0, rollouts=0)
        self.identity['inference_code_sha256']['eval_sim.pickcube_policy'] = file_sha256(__file__)


class PickCubePolicy:
    @classmethod
    def from_pretrained(cls, checkpoint, *, cache_dir=None, local_files_only=False, **kwargs):
        """Load a local policy checkpoint, fetching its pinned SigLIP if necessary.

        Keep the original data_contract, including language.pt, and copy the
        original artifact_sha256.txt into data_contract when relocating a model.
        All other arguments are forwarded to the existing local constructor.
        T5 and the original RDT initialization weights are not downloaded.
        """
        import yaml

        checkpoint = Path(checkpoint).resolve()
        if kwargs.get("vision_path") is not None:
            return cls(checkpoint, **kwargs)
        saved = yaml.safe_load((checkpoint / "data_contract" / "training_config.yaml").read_text())
        vision_path = Path(saved["arguments"]["pretrained_vision_encoder_name_or_path"])
        if not all((vision_path / name).is_file() for name in VISION_FILES):
            # Validate the frozen language/data and original evidence before any download.
            training_vision_provenance(checkpoint, saved, kwargs.get("training_artifacts"))
            repository = re.fullmatch(r"models--([^/]+)--([^/]+)", vision_path.parent.parent.name)
            if (vision_path.parent.name != "snapshots" or repository is None
                    or re.fullmatch(r"[0-9a-f]{40}", vision_path.name) is None):
                raise ValueError("Cannot infer a frozen Hugging Face revision; provide a local vision_path")
            from huggingface_hub import snapshot_download
            vision_path = Path(snapshot_download(
                repo_id=f"{repository[1]}/{repository[2]}", revision=vision_path.name,
                allow_patterns=list(VISION_FILES), cache_dir=cache_dir,
                local_files_only=local_files_only,
            ))
        kwargs["vision_path"] = vision_path
        return cls(checkpoint, **kwargs)

    def __init__(self, checkpoint, *, weights="ema", vision_path=None, device="cuda:0", training_artifacts=None,
                 precision="fp32", post_first_noise_scale=1.0, prior_guidance_scale=1.0, null_guidance_scale=1.0):
        import inspect
        from eval_sim.pickcube_random import validate_post_first_noise_scale
        self.post_first_noise_scale = validate_post_first_noise_scale(post_first_noise_scale)
        if isinstance(prior_guidance_scale, bool) or not math.isfinite(prior_guidance_scale) or prior_guidance_scale < 1:
            raise ValueError("Prior guidance scale must be finite and >= 1")
        self.prior_guidance_scale = float(prior_guidance_scale)
        if isinstance(null_guidance_scale, bool) or not math.isfinite(null_guidance_scale) or null_guidance_scale < 1:
            raise ValueError('Null guidance scale must be finite and >= 1')
        self.null_guidance_scale = float(null_guidance_scale)
        if self.null_guidance_scale != 1 and (self.prior_guidance_scale != 1 or self.post_first_noise_scale != 1):
            raise ValueError('Null guidance cannot be combined with prior guidance or noise scaling')
        if self.prior_guidance_scale != 1 and self.post_first_noise_scale != 1:
            raise ValueError("Prior guidance and noise scaling are separate diagnostics")
        from importlib.metadata import version
        import torch
        from safetensors.torch import load_model
        import yaml
        from models.multimodal_encoder.siglip_encoder import SiglipVisionTower
        from models.rdt_runner import RDTRunner

        checkpoint = Path(checkpoint).resolve()
        marker = checkpoint / "training_state.json"
        progress = json.loads(marker.read_text())  # marker is written last by training
        if (progress.get("version") != 1 or type(progress.get("global_step")) is not int
                or progress["global_step"] < 0):
            raise ValueError("Expected a completed training checkpoint")
        contract = checkpoint / "data_contract"
        self.manifest = read_manifest(contract / "manifest.json")
        camera = self.manifest.get("camera_config", dict(height=256, width=256))
        self.native_image_size = (camera["height"], camera["width"])
        saved = yaml.safe_load((contract / "training_config.yaml").read_text())
        config = saved["config"]
        style = config["model"].get("body_style", {})
        self.style_enabled = bool(style.get("enabled"))
        from models.body_style import z_dropout_probability
        if self.null_guidance_scale != 1 and not z_dropout_probability(style):
            raise ValueError('Null guidance requires a checkpoint trained with z dropout and a learned null')
        if self.prior_guidance_scale != 1 and not self.style_enabled:
            raise ValueError("Prior guidance requires a Style checkpoint")
        if self.style_enabled:
            index = contract / "body_style_cache_index.json"
            if not _style_geometry_matches(
                index,
                contract / "manifest.json",
                style["calibration"],
                policy_only=(style.get("training_mode") == "policy_only"
                             and self.manifest.get("dataset_name") == "maniways_air_goal_real"),
            ):
                raise ValueError("Style checkpoint geometry identity differs from its training contract")
            for key in ("min", "max"):
                if style["posterior"].get(f"joint_{key}") != self.manifest["normalization"][f"state_{key}"][:7]:
                    raise ValueError("Style Posterior must use the checkpoint's fixed train joint bounds")
        if config["common"] != dict(img_history_size=2, action_chunk_size=64, num_cameras=3, state_dim=128):
            raise ValueError("Checkpoint model dimensions disagree with data contract")
        vision_path = Path(vision_path or saved["arguments"]["pretrained_vision_encoder_name_or_path"]).resolve()
        provenance = verify_vision_provenance(checkpoint, saved, vision_path, training_artifacts)
        self.device = torch.device(device)
        self.precision = resolve_precision(self.device, precision)
        self.dtype = torch.bfloat16 if self.precision == "bf16" else torch.float32
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
            if self.precision == "bf16" and not torch.cuda.is_bf16_supported():
                raise RuntimeError("BF16 inference requires CUDA BF16 support; use precision=fp32")
        self.vision = SiglipVisionTower(str(vision_path), args=None).to(self.device, dtype=self.dtype).eval()
        self.processor = self.vision.image_processor
        if self.vision.hidden_size != config["model"]["img_token_dim"]:
            raise ValueError("Vision encoder width differs from training")
        self.model = RDTRunner(
            action_dim=128, pred_horizon=64, config=config["model"],
            lang_token_dim=config["model"]["lang_token_dim"],
            img_token_dim=config["model"]["img_token_dim"], state_token_dim=128,
            max_lang_cond_len=config["dataset"]["tokenizer_max_length"],
            img_cond_len=6 * self.vision.num_patches,
            img_pos_embed_config=[("image", (2, 3, -self.vision.num_patches))],
            lang_pos_embed_config=[("lang", -config["dataset"]["tokenizer_max_length"])],
            dtype=torch.float32,
        )
        if weights not in ("ema", "raw"):
            raise ValueError("weights must be ema or raw")
        weight_path = checkpoint / ("ema/model.safetensors" if weights == "ema" else "model.safetensors")
        load_model(self.model, str(weight_path), strict=True, device="cpu")
        self.model.to(self.device).eval().requires_grad_(False)
        self.vision.requires_grad_(False)
        artifact = torch.load(contract / "language.pt", map_location="cpu", weights_only=True)
        language = artifact["embeddings"]
        if (artifact["instruction"] != self.manifest["instruction"] or artifact["model"] != "google/t5-v1_1-xxl"
                or language.ndim != 2 or not 0 < language.shape[0] <= 1024
                or language.shape[1] != 4096 or not language.is_floating_point()
                or not torch.isfinite(language).all()):
            raise ValueError("Invalid frozen language embedding")
        self.language = language.unsqueeze(0).to(self.device, dtype=self.dtype)
        self.language_mask = torch.ones(self.language.shape[:2], dtype=torch.bool, device=self.device)
        self.mask = torch.zeros(1, 1, 128, device=self.device, dtype=self.dtype)
        self.mask[..., STATE_INDICES] = 1
        self.frequency = torch.tensor([CONTROL_FREQUENCY], device=self.device, dtype=self.dtype)
        self.normalizer = PickCubeNormalization(self.manifest["normalization"])
        self.action_sampler = None
        self.input_sha256 = None
        if self.style_enabled:
            self.style_z, self.style_source = None, None
            self.prior_sampler = None
            self.initial_image_token_mask = (torch.arange(6*self.vision.num_patches, device=self.device)
                                             >= 3*self.vision.num_patches).unsqueeze(0)
        self.identity = {
            "checkpoint": str(checkpoint), "global_step": progress["global_step"], "weights": weights,
            "weights_sha256": file_sha256(weight_path), "vision_path": str(vision_path),
            "contract_sha256": {p.name: file_sha256(p) for p in (
                contract / "manifest.json", contract / "language.pt", contract / "training_config.yaml")},
            "device": str(self.device), "model_dtype": "float32", "compute_dtype": str(self.dtype),
            "model_parameters": sum(p.numel() for p in self.model.parameters()),
            "vision_config": self.vision.config.to_dict(), "image_processor": self.processor.to_dict(),
            "vision_files_sha256": {p.name: file_sha256(p) for p in sorted(Path(vision_path).glob("*"))
                                    if p.is_file() and p.suffix in (".json", ".safetensors", ".bin")},
            "vision_provenance": provenance,
            "inference_code_sha256": {cls.__module__: file_sha256(Path(inspect.getfile(cls))) for cls in (
                RDTRunner, type(self.model.model), SiglipVisionTower,
                type(self.model.noise_scheduler), type(self.model.noise_scheduler_sample))},
            "library_versions": {name: version(name) for name in ("torch", "diffusers", "transformers")},
        }
        self.identity["inference_code_sha256"][ActionSampler.__module__] = file_sha256(Path(inspect.getfile(ActionSampler)))
        self.identity["inference_code_sha256"]["eval_sim.pickcube_policy"] = file_sha256(Path(__file__))
        self.identity["action_sampling"] = dict(version=1, generator="private Torch generator on action device",
            draws="one native torch.randn per chunk; stream restarted with actual action seed at reset",
            scheduler="deterministic dpmsolver++", audit="actual noise and generator-state SHA256 per chunk")
        if self.post_first_noise_scale != 1:
            self.identity['post_first_noise_scale'] = self.post_first_noise_scale
        if self.prior_guidance_scale != 1:
            self.identity['prior_guidance'] = dict(scale=self.prior_guidance_scale, start_chunk=1,
                reference='fixed initial-observation prior mean',
                prediction_type=self.model.noise_scheduler_sample.config.prediction_type)
        if self.null_guidance_scale != 1:
            self.identity['null_guidance'] = dict(scale=self.null_guidance_scale, start_chunk=1,
                reference='learned checkpoint style_null_z', reference_z=self.model.style_null_z.float().cpu().tolist(),
                prediction_type=self.model.noise_scheduler_sample.config.prediction_type)
        self.identity["randomness_environment"] = dict(torch=torch.__version__, cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(), device_type=self.device.type,
            device_name=torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else "cpu")
        if self.style_enabled:
            from models.body_style import JointPosterior
            self.identity["body_style"] = dict(latent_dim=style["latent_dim"], encoder_type=style["posterior"]["encoder_type"],
                                               cache_index_sha256=style["calibration"]["cache_index_sha256"],
                                               sampling="once from initial c0 per task; explicit z overrides")
            self.identity["inference_code_sha256"][JointPosterior.__module__] = file_sha256(Path(inspect.getfile(JointPosterior)))
            self.identity["inference_code_sha256"][PriorSampler.__module__] = file_sha256(Path(inspect.getfile(PriorSampler)))
            self.identity["prior_sampling"] = dict(version=1, generator="private Torch generator on distribution device",
                default_seed="SHA256(prior-v1:<actual action seed>), first 8 bytes little-endian",
                draws="once from c0 per reset; task-constant z")
        with inference_context(self.device, self.precision):
            self.identity["execution_precision"] = dict(
                precision=self.precision, vision_dtype=str(self.vision.dtype),
                autocast_enabled=self.precision == "bf16",
                matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32 if self.device.type == "cuda" else None,
                cudnn_allow_tf32=torch.backends.cudnn.allow_tf32 if self.device.type == "cuda" else None)
        if any(self.identity["vision_files_sha256"].get(name) != provenance["expected_files_sha256"][name]
               for name in VISION_FILES):
            raise ValueError("SigLIP files changed while loading the policy")

    @property
    def prediction_state(self):
        sampler = getattr(self, "action_sampler", None)
        return dict(action_sampling=None if sampler is None else sampler.state,
                    input_sha256=getattr(self, "input_sha256", None))

    @property
    def style_state(self):
        if not getattr(self, "style_enabled", False):
            return None
        state = dict(source=self.style_source,
                     z=None if self.style_z is None else self.style_z[0].float().cpu().tolist())
        if self.prior_sampler is not None:
            state["prior_sampling"] = dict(seed=self.prior_sampler.seed, draws=self.prior_sampler.draws,
                                           last_draw=self.prior_sampler.last_draw)
        if getattr(self, 'guidance_reference_z', None) is not None:
            state['prior_guidance'] = dict(reference_z=self.guidance_reference_z[0].float().cpu().tolist(),
                initial_input_sha256=self.guidance_initial_input, effective_scale=self.guidance_effective_scale,
                prediction_type=self.model.noise_scheduler_sample.config.prediction_type)
        if getattr(self, 'null_guidance_scale', 1) != 1:
            state['null_guidance'] = dict(reference_z=self.model.style_null_z.float().cpu().tolist(),
                effective_scale=getattr(self, 'null_guidance_effective_scale', 1.),
                prediction_type=self.model.noise_scheduler_sample.config.prediction_type)
        return state

    def reset(self, seed, *, style_z=None, prior_seed=None):
        import torch
        seed = validate_action_seed(seed)
        if prior_seed is not None:
            validate_prior_seed(prior_seed)
            if not getattr(self, "style_enabled", False) or style_z is not None:
                raise ValueError("Prior seed requires autonomous Style sampling, without an explicit z")
        if style_z is not None and not getattr(self, "style_enabled", False):
            raise ValueError("An explicit Style z requires a Style checkpoint")
        if getattr(self, "style_enabled", False):
            z = None
            if style_z is not None:
                z = torch.as_tensor(style_z, dtype=torch.float32, device=self.device)
                if z.ndim == 1:
                    z = z.unsqueeze(0)
                if z.shape != (1, self.model.body_style_config["latent_dim"]) or not torch.isfinite(z).all():
                    raise ValueError("Task Style z must be finite [latent_dim] or [1,latent_dim]")
                z = z.detach().clone()
            self.style_z, self.style_source = z, None if z is None else "fixed"
            self.prior_sampler = (PriorSampler(prior_seed_for(seed) if prior_seed is None else prior_seed, self.device)
                                  if z is None else None)
        self.action_sampler = ActionSampler(seed, self.device,
            post_first_noise_scale=getattr(self, 'post_first_noise_scale', 1.0))
        self.input_sha256 = None
        self.guidance_reference_z = None
        self.guidance_initial_input = None
        self.guidance_effective_scale = 1.0
        self.null_guidance_effective_scale = 1.0

    def initialize_prior_guidance(self, qpos, current):
        """Freeze c0 for an offline post-first query, without drawing action noise."""
        import torch
        if not self.style_enabled or self.action_sampler is None or self.action_sampler.draws != 0:
            raise ValueError("Initialize guidance from c0 immediately after reset")
        if self.guidance_reference_z is not None:
            raise ValueError("Guidance reference is already frozen")
        pixels = image_history(None, current, self.processor, native_size=self.native_image_size).to(self.device, dtype=self.dtype)
        state = torch.from_numpy(self.normalizer.encode_state(qpos)).reshape(1, 1, 128).to(self.device, dtype=self.dtype)
        with inference_context(self.device, self.precision):
            images = self.vision(pixels).reshape(1, -1, self.vision.hidden_size)
            mean, _ = self.model.prior(images, self.initial_image_token_mask, state[:, 0], self.language, self.language_mask)
        self._freeze_guidance(mean, qpos, current)

    def _freeze_guidance(self, mean, qpos, current):
        self.guidance_reference_z = mean.detach().clone()
        self.guidance_initial_input = dict(qpos=hashlib.sha256(np.asarray(qpos, dtype=np.float64).tobytes()).hexdigest(),
            current={name: hashlib.sha256(np.ascontiguousarray(current[name]).tobytes()).hexdigest() for name in CAMERAS})

    def predict(self, qpos, previous, current, *, post_first_query=False):
        import torch
        if getattr(self, "action_sampler", None) is None:
            raise ValueError("Call reset(seed) before policy inference")
        guidance_scale = getattr(self, 'prior_guidance_scale', 1.0)
        if post_first_query and (self.guidance_reference_z is None or self.action_sampler.draws != 0):
            raise ValueError("Offline post-first query requires initialized c0 and an unused action stream")
        native_size = getattr(self, "native_image_size", (256, 256))
        pixels = image_history(previous, current, self.processor, native_size=native_size).to(self.device, dtype=self.dtype)
        state = torch.from_numpy(self.normalizer.encode_state(qpos)).reshape(1, 1, 128)
        state = state.to(self.device, dtype=self.dtype)
        def digest(value):
            return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
        self.input_sha256 = dict(qpos=digest(np.asarray(qpos, dtype=np.float64)),
            current={name: digest(current[name]) for name in CAMERAS},
            previous=None if previous is None else {name: digest(previous[name]) for name in CAMERAS})
        with inference_context(self.device, self.precision):
            images = self.vision(pixels).reshape(1, -1, self.vision.hidden_size)
            style_kwargs = {}
            if getattr(self, "style_enabled", False):
                needs_reference = guidance_scale != 1 and self.guidance_reference_z is None
                if needs_reference and (self.action_sampler.draws != 0 or previous is not None):
                    raise ValueError("Guidance requires the actual initial observation")
                if self.style_z is None or needs_reference:
                    if self.style_z is None and self.prior_sampler is None:
                        raise ValueError("Call reset(seed) before autonomous Prior inference")
                    initial_images = images
                    if previous is not None:
                        initial_pixels = image_history(None, current, self.processor, native_size=native_size).to(self.device, dtype=self.dtype)
                        initial_images = self.vision(initial_pixels).reshape(1, -1, self.vision.hidden_size)
                    mean, logvar = self.model.prior(initial_images, self.initial_image_token_mask, state[:, 0],
                                                    self.language, self.language_mask)
                    if needs_reference:
                        self._freeze_guidance(mean, qpos, current)
                    if self.style_z is None:
                        self.style_z, self.style_source = self.prior_sampler.sample(mean, logvar), "prior"
                style_kwargs["style_z"] = self.style_z
                self.guidance_effective_scale = guidance_scale if (post_first_query or self.action_sampler.draws > 0) else 1.0
                if self.guidance_effective_scale != 1:
                    style_kwargs.update(guidance_reference_z=self.guidance_reference_z, guidance_scale=self.guidance_effective_scale)
                self.null_guidance_effective_scale = (getattr(self, 'null_guidance_scale', 1.)
                                                     if self.action_sampler.draws > 0 else 1.)
                if self.null_guidance_effective_scale != 1:
                    style_kwargs.update(guidance_reference_z=self.model.style_null_z.detach()[None, :],
                                        guidance_scale=self.null_guidance_effective_scale)
            actions = self.action_sampler.predict_action(self.model, self.language, self.language_mask, images,
                                                         state, self.mask, self.frequency, **style_kwargs)
        unified = actions[0].float().cpu().numpy()
        try:
            if unified.shape != (64, 128):
                raise ValueError("Expected a 64 x 128 model output")
            result = self.normalizer.decode_action(unified)
        except ValueError as exc:
            raise InvalidPrediction(str(exc), unified, "normalized_action_128") from exc
        if result.shape != (64, 8) or not np.isfinite(result).all():
            raise InvalidPrediction("Policy returned an invalid action chunk", result, "physical_action_8")
        return result


class PolicyProcess:
    """Keep simulator and model dependencies in their existing Python environments."""

    def __init__(self, python, checkpoint, *, weights="ema", vision_path=None, device="cuda:0", timeout=600,
                 training_artifacts=None, precision="fp32", post_first_noise_scale=1.0, prior_guidance_scale=1.0,
                 null_guidance_scale=1.0):
        if not np.isfinite(timeout) or timeout <= 0:
            raise ValueError("Policy response timeout must be finite and positive")
        self.timeout = timeout
        self.style_state = None
        self.prediction_state = None
        self._response_buffer = bytearray()
        self.temporary = tempfile.TemporaryDirectory(prefix="pickcube-policy-")
        self.request_path = Path(self.temporary.name) / "request.npz"
        self.result_path = Path(self.temporary.name) / "actions.npy"
        command = [str(python), "-m", "eval_sim.pickcube_policy", "--worker", "--checkpoint", str(Path(checkpoint).resolve()),
                   "--weights", weights, "--device", device, "--precision", precision]
        if vision_path:
            command.extend(["--vision-path", str(Path(vision_path).resolve())])
        if training_artifacts is not None:
            command.extend(["--training-artifacts", str(Path(training_artifacts).resolve())])
        if post_first_noise_scale != 1:
            command.extend(['--post-first-noise-scale', str(post_first_noise_scale)])
        if prior_guidance_scale != 1:
            command.extend(['--prior-guidance-scale', str(prior_guidance_scale)])
        if null_guidance_scale != 1:
            command.extend(['--null-guidance-scale', str(null_guidance_scale)])
        environment = dict(os.environ)
        for key in ("PYTHONHOME", "PYTHONPATH"):
            environment.pop(key, None)
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        self.process = None
        try:
            self.process = subprocess.Popen(command, cwd=Path(__file__).resolve().parents[1], env=environment,
                                            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            os.set_blocking(self.process.stdout.fileno(), False)
            self.identity = self._receive()["identity"]
            self.identity["policy_python"] = str(python)
        except BaseException:
            self.close()
            raise

    def _receive(self):
        deadline = time.monotonic() + self.timeout
        while b"\n" not in self._response_buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([self.process.stdout], [], [], remaining)[0]:
                raise TimeoutError(f"Policy process did not send a complete response within {self.timeout} seconds")
            try:
                chunk = os.read(self.process.stdout.fileno(), 65536)
            except BlockingIOError:
                continue
            if not chunk:
                detail = "an incomplete response" if self._response_buffer else "no response"
                raise RuntimeError(f"Policy process exited with {detail}; see stderr")
            self._response_buffer.extend(chunk)
        line, _, rest = self._response_buffer.partition(b"\n")
        self._response_buffer = bytearray(rest)
        response = json.loads(line)
        if not isinstance(response, dict):
            raise ValueError("Policy response must be a JSON object")
        if "body_style" in response:
            self.style_state = response["body_style"]
        if "prediction_state" in response:
            self.prediction_state = response["prediction_state"]
        if "error" in response:
            if response.get("type") == "InvalidPrediction":
                raise InvalidPrediction(response["error"], np.load(self.result_path, allow_pickle=False),
                                        response["representation"])
            exception = ValueError if response.get("type") == "ValueError" else RuntimeError
            raise exception(response["error"])
        return response

    def _send(self, **request):
        self.process.stdin.write((json.dumps(request) + "\n").encode())
        self.process.stdin.flush()
        return self._receive()

    def reset(self, seed, *, style_z=None, prior_seed=None):
        request = dict(op="reset", seed=validate_action_seed(seed))
        if style_z is not None:
            request["style_z"] = np.asarray(style_z, dtype=np.float32).tolist()
        if prior_seed is not None:
            request["prior_seed"] = validate_prior_seed(prior_seed)
        self._send(**request)

    def predict(self, qpos, previous, current):
        arrays = {"qpos": np.asarray(qpos)}
        arrays.update({f"current_{name}": current[name] for name in CAMERAS})
        if previous is not None:
            arrays.update({f"previous_{name}": previous[name] for name in CAMERAS})
        np.savez(self.request_path, **arrays)
        self.result_path.unlink(missing_ok=True)
        self._send(op="predict", request=str(self.request_path), result=str(self.result_path), previous=previous is not None)
        return np.load(self.result_path, allow_pickle=False)

    def close(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            self.process.stdin.close()
            self.process.stdout.close()
        self.temporary.cleanup()


def worker_main():
    import argparse
    from contextlib import redirect_stdout
    parser = argparse.ArgumentParser(description="Internal local policy process")
    parser.add_argument("--worker", action="store_true", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--weights", choices=("ema", "raw"), default="ema")
    parser.add_argument("--vision-path")
    parser.add_argument("--training-artifacts", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument('--post-first-noise-scale', type=float, default=1.0)
    parser.add_argument('--prior-guidance-scale', type=float, default=1.0)
    parser.add_argument('--null-guidance-scale', type=float, default=1.0)
    parser.add_argument("--precision", choices=("auto", "bf16", "fp32"), default="fp32",
                        help="Full FP32 by default on CPU/CUDA; auto also selects FP32")
    args = parser.parse_args()
    protocol = sys.stdout
    policy = None

    def reply(value):
        if policy is not None:
            value["prediction_state"] = policy.prediction_state
        if policy is not None and policy.style_state is not None:
            value["body_style"] = policy.style_state
        protocol.write(json.dumps(value) + "\n")
        protocol.flush()

    with redirect_stdout(sys.stderr):
        try:
            policy = PickCubePolicy(args.checkpoint, weights=args.weights, vision_path=args.vision_path, device=args.device,
                                    training_artifacts=args.training_artifacts, precision=args.precision,
                                    post_first_noise_scale=args.post_first_noise_scale,
                                    prior_guidance_scale=args.prior_guidance_scale,
                                    null_guidance_scale=args.null_guidance_scale)
            reply(dict(identity=policy.identity))
            for line in sys.stdin:
                request = json.loads(line)
                try:
                    if request["op"] == "reset":
                        policy.reset(request["seed"], **{key: request[key] for key in ("style_z", "prior_seed") if key in request})
                    elif request["op"] == "predict":
                        with np.load(request["request"], allow_pickle=False) as arrays:
                            current = {name: arrays[f"current_{name}"] for name in CAMERAS}
                            previous = {name: arrays[f"previous_{name}"] for name in CAMERAS} if request["previous"] else None
                            actions = policy.predict(arrays["qpos"], previous, current)
                        np.save(request["result"], actions, allow_pickle=False)
                    else:
                        raise ValueError("Unknown policy request")
                    reply(dict(ok=True))
                except InvalidPrediction as exc:
                    np.save(request["result"], exc.prediction, allow_pickle=False)
                    reply(dict(type="InvalidPrediction", error=str(exc), representation=exc.representation))
                except Exception as exc:
                    reply(dict(type=type(exc).__name__, error=str(exc)))
        except Exception as exc:
            reply(dict(type=type(exc).__name__, error=str(exc)))
            raise


if __name__ == "__main__":
    worker_main()
