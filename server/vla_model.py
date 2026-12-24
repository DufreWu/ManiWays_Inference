import importlib
import json
import math
from pathlib import Path
import sys
import threading

import numpy as np
import yaml

from common import config, ROOT


def _resolve_config_path(value):
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()

_REQUIRED_CHECKPOINT_FILES = (
    "README.md",
    "config.json",
    "body_scale.json",
    "model.safetensors",
    "ema/model.safetensors",
    "training_state.json",
    "data_contract/training_config.yaml",
    "data_contract/manifest.json",
    "data_contract/language.pt",
    "data_contract/body_style_aux_index.json",
    "data_contract/body_style_cache_index.json",
)


class ModelConfigurationError(RuntimeError):
    pass


class ModelInferenceError(RuntimeError):
    pass


class LanguageEmbedder:
    """A028-K4 language feature contract: T5 v1.1 XXL, 4096 dimensions."""

    def __init__(self, contract, config, checkpoint_path, device, dtype):
        import torch

        self.torch = torch
        self.mode = config.get("mode", "precomputed")
        self.device = torch.device(device)
        self.dtype = dtype
        self.max_length = int(contract.architecture["max_lang_cond_len"])
        configured_max_length = int(config.get("max_length", self.max_length))
        if configured_max_length != self.max_length:
            raise ModelConfigurationError(
                f"language max_length {configured_max_length} disagrees with "
                f"checkpoint max_lang_cond_len {self.max_length}"
            )
        self.feature_dim = int(contract.architecture["lang_token_dim"])
        self.expected_instruction = contract.manifest["instruction"]
        self.model_id = config.get("model_id")
        self.local_files_only = bool(config.get("local_files_only", True))
        self._cache = {}
        self._artifact = None
        self._tokenizer = None
        self._encoder = None
        expected_dtype = getattr(torch, dtype)
        if self.mode == "precomputed":
            path = checkpoint_path / config["artifact"]
            self._artifact = torch.load(path, map_location="cpu", weights_only=False)
            self._validate_precomputed(expected_dtype)
        elif self.mode == "online":
            self._load_online_encoder(expected_dtype)
        else:
            raise ModelConfigurationError(
                f"unsupported language mode {self.mode!r}; expected precomputed or online"
            )

    def _validate_precomputed(self, expected_dtype):
        expected = self._artifact.get("instruction")
        model = self._artifact.get("model")
        embeddings = self._artifact.get("embeddings")
        empty = self._artifact.get("empty_embeddings")
        if model != "google/t5-v1_1-xxl":
            raise ModelConfigurationError(f"unexpected language artifact model: {model!r}")
        if expected != self.expected_instruction:
            raise ModelConfigurationError(
                "precomputed language instruction disagrees with manifest"
            )
        for name, tensor in (("embeddings", embeddings), ("empty_embeddings", empty)):
            if not hasattr(tensor, "shape") or tensor.ndim != 2:
                raise ModelConfigurationError(f"language artifact {name} must be rank 2")
            if tensor.shape[1] != self.feature_dim:
                raise ModelConfigurationError(
                    f"language artifact {name} feature dimension is {tensor.shape[1]}, "
                    f"expected {self.feature_dim}"
                )
            if tensor.shape[0] > self.max_length:
                raise ModelConfigurationError(
                    f"language artifact {name} exceeds max sequence length {self.max_length}"
                )
            if tensor.dtype != expected_dtype:
                raise ModelConfigurationError(
                    f"language artifact {name} dtype is {tensor.dtype}, expected {expected_dtype}"
                )
            if not self.torch.isfinite(tensor.float()).all():
                raise ModelConfigurationError(f"language artifact {name} contains non-finite values")
        if not isinstance(expected, str) or not expected:
            raise ModelConfigurationError("precomputed language instruction is missing")
        self._artifact["attention_mask"] = self.torch.ones(
            (1, embeddings.shape[0]), dtype=self.torch.bool
        )
        self._artifact["empty_attention_mask"] = self.torch.ones(
            (1, empty.shape[0]), dtype=self.torch.bool
        )

    def _load_online_encoder(self, expected_dtype):
        from transformers import AutoTokenizer, T5EncoderModel

        if not self.model_id or not Path(self.model_id).expanduser().is_dir():
            raise ModelConfigurationError(
                "online language mode requires a local T5 model directory in language.model_id"
            )
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            model_max_length=self.max_length,
            local_files_only=self.local_files_only,
        )
        self._encoder = T5EncoderModel.from_pretrained(
            self.model_id,
            torch_dtype=expected_dtype,
            local_files_only=self.local_files_only,
            low_cpu_mem_usage=True,
        ).eval().to(self.device, dtype=expected_dtype)

    @property
    def instruction(self):
        return self._artifact.get("instruction") if self._artifact else None

    def encode(self, instruction):
        if not isinstance(instruction, str) or not instruction:
            raise ModelInferenceError("language instruction must be a non-empty string")
        if self.mode == "precomputed":
            if instruction != self.instruction:
                raise ModelInferenceError(
                    "precomputed language mode only supports the checkpoint instruction: "
                    f"{self.instruction}"
                )
            return (
                self._artifact["embeddings"].unsqueeze(0).to(self.device),
                self._artifact["attention_mask"].to(self.device),
            )
        if instruction in self._cache:
            embeddings, mask = self._cache[instruction]
            return embeddings, mask
        tokenized = self._tokenizer(
            instruction,
            return_tensors="pt",
            add_special_tokens=True,
            padding="longest",
            truncation=True,
            max_length=self.max_length,
            return_attention_mask=True,
        )
        input_ids = tokenized["input_ids"].to(self.device)
        mask = tokenized["attention_mask"].to(self.device, dtype=self.torch.bool)
        with self.torch.no_grad():
            embeddings = self._encoder(
                input_ids=input_ids,
                attention_mask=mask,
            ).last_hidden_state.detach()
        if embeddings.shape[1] != int(mask.sum()) or embeddings.shape[2] != self.feature_dim:
            raise ModelInferenceError(
                f"online language output {tuple(embeddings.shape)} disagrees with "
                f"mask length {int(mask.sum())} and feature dimension {self.feature_dim}"
            )
        if embeddings.dtype != getattr(self.torch, self.dtype):
            raise ModelInferenceError(
                f"online language output dtype {embeddings.dtype} is not {self.dtype}"
            )
        self._cache[instruction] = (embeddings, mask)
        return embeddings, mask


class CheckpointContract:
    """Validated data semantics extracted from the checkpoint bundle."""

    def __init__(self, checkpoint_path):
        self.root = Path(checkpoint_path).expanduser().resolve()
        missing = [name for name in _REQUIRED_CHECKPOINT_FILES if not (self.root / name).is_file()]
        if missing:
            raise ModelConfigurationError(
                "checkpoint bundle is incomplete; missing: " + ", ".join(missing)
            )
        self.architecture = json.loads((self.root / "config.json").read_text())
        self.manifest = json.loads(
            (self.root / "data_contract/manifest.json").read_text()
        )
        self.training = yaml.safe_load(
            (self.root / "data_contract/training_config.yaml").read_text()
        )
        self.normalization = self.manifest["normalization"]
        self._validate()

    def _validate(self):
        common = self.training["config"]["common"]
        required = {
            "action_chunk_size": common["action_chunk_size"],
            "img_history_size": common["img_history_size"],
            "control_frequency_hz": self.manifest["control_frequency_hz"],
        }
        for name in ("action_chunk_size", "img_history_size"):
            if required[name] != self.manifest[name]:
                raise ModelConfigurationError(f"checkpoint {name} disagreement")
        if self.architecture["pred_horizon"] != common["action_chunk_size"]:
            raise ModelConfigurationError("checkpoint prediction horizon disagreement")
        if not self.architecture.get("body_style", {}).get("enabled"):
            raise ModelConfigurationError("A028-K4 ManiWays body-style configuration is missing")
        expected_shape = (self.manifest["action_chunk_size"], 128)
        if expected_shape[0] != 64:
            raise ModelConfigurationError(f"unsupported action horizon: {expected_shape[0]}")
        for key in ("state_min", "state_max", "action_min", "action_max"):
            if len(self.normalization[key]) != 8:
                raise ModelConfigurationError(f"{key} must contain seven joints and gripper")
        if self.manifest["camera_slots"] != {
            "cam_high": "external",
            "cam_right_wrist": "wrist",
            "cam_left_wrist": "external_top",
        }:
            raise ModelConfigurationError("unexpected checkpoint camera-slot contract")

    @property
    def horizon(self):
        return int(self.manifest["action_chunk_size"])

    @property
    def control_frequency_hz(self):
        return float(self.manifest["control_frequency_hz"])

    @property
    def action_step_s(self):
        return 1.0 / self.control_frequency_hz

    def normalize_state(self, q, gripper_position):
        values = np.asarray([*q, gripper_position], dtype=np.float64)
        low = np.asarray(self.normalization["state_min"], dtype=np.float64)
        high = np.asarray(self.normalization["state_max"], dtype=np.float64)
        span = high - low
        if not np.all(span > 0):
            raise ModelConfigurationError("invalid state normalization range")
        return (values - low) / span * 2.0 - 1.0

    def denormalize_action(self, normalized):
        values = np.asarray(normalized, dtype=np.float64)
        low = np.asarray(self.normalization["action_min"], dtype=np.float64)
        high = np.asarray(self.normalization["action_max"], dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != 8:
            raise ModelInferenceError(
                f"ManiWays runtime returned {values.shape}; expected (horizon, 8)"
            )
        if not np.isfinite(values).all():
            raise ModelInferenceError("ManiWays runtime returned non-finite actions")
        return (values + 1.0) / 2.0 * (high - low) + low


class VLAModel:
    """Backward-compatible mock model."""

    mode = "mock"
    action_semantics = "joint_delta_rad"
    action_step_s = 0.0
    horizon = 1

    def predict(
        self,
        images,
        q,
        instruction,
        camera_metadata=None,
        image_history=None,
        gripper_position_m=None,
    ):
        return [[0.005, 0, 0, 0, 0, 0, 0]]


class ManiWaysRDTModel:
    """Adapter for a verified checkpoint-specific ManiWays runtime.

    The checkpoint contains custom posterior/prior/style_projection modules, so
    this class deliberately never falls back to the upstream RDTRunner.
    """

    mode = "rdt"
    action_semantics = "joint_delta_rad_plus_gripper"

    def __init__(self, model_config):
        self.contract = CheckpointContract(model_config["checkpoint_path"])
        self.horizon = self.contract.horizon
        self.action_step_s = self.contract.action_step_s
        self.control_frequency_hz = self.contract.control_frequency_hz
        self.device = model_config["device"]
        self.dtype = model_config["dtype"]
        self.weights = model_config.get("weights", "ema")
        self.weights_path = self.contract.root / (
            "ema/model.safetensors" if self.weights == "ema" else "model.safetensors"
        )
        if self.weights not in ("raw", "ema") or not self.weights_path.is_file():
            raise ModelConfigurationError(f"invalid checkpoint weights selection: {self.weights}")
        self.language_config = model_config["language"]
        self.view_order = tuple(model_config["vision"]["view_order"])
        self.history_size = int(model_config["vision"]["history_size"])
        if self.history_size != 2 or set(self.view_order) != {"front", "left", "wrist"}:
            raise ModelConfigurationError("A028-K4 requires two frames and all three views")

        self.language = LanguageEmbedder(
            self.contract,
            self.language_config,
            self.contract.root,
            self.device,
            self.dtype,
        )
        self._language = self.language._artifact
        self.runtime = self._load_runtime(model_config)

    def _load_runtime(self, model_config):
        implementation = model_config["implementation"]
        runtime_mode = implementation.get("runtime_mode", "strict")
        if runtime_mode not in ("strict", "prototype"):
            raise ModelConfigurationError(f"invalid runtime_mode: {runtime_mode}")
        self.runtime_mode = runtime_mode
        self.mode = "rdt-prototype" if runtime_mode == "prototype" else "rdt"
        module_name = implementation["module"]
        factory_name = implementation["factory"]
        source_path = implementation.get("source_path")
        local_server_path = Path(__file__).resolve().parent
        if (local_server_path / "maniways_rdt").is_dir():
            server_path = str(local_server_path)
            if server_path in sys.path:
                sys.path.remove(server_path)
            sys.path.insert(0, server_path)
        if source_path:
            source_path = Path(source_path).expanduser().resolve()
            if not source_path.exists():
                raise ModelConfigurationError(f"ManiWays implementation path is missing: {source_path}")
            sys.path.insert(0, str(source_path))
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            raise ModelConfigurationError(
                "verified ManiWays-specific runtime is unavailable; the official RDT "
                "implementation cannot load 76 checkpoint body-style keys. "
                f"Missing module {module_name!r} or dependency: {exc}."
            ) from exc
        factory = getattr(module, factory_name, None)
        if not callable(factory):
            raise ModelConfigurationError(
                f"ManiWays runtime module must expose factory {module_name}.{factory_name}"
            )
        runtime = factory(
            checkpoint_path=self.contract.root,
            weights_path=self.weights_path,
            architecture=self.contract.architecture,
            training_config=self.contract.training,
            manifest=self.contract.manifest,
            language_artifact=self._language,
            device=self.device,
            dtype=self.dtype,
            runtime_mode=runtime_mode,
        )
        if not callable(getattr(runtime, "predict_normalized", None)):
            raise ModelConfigurationError(
                "ManiWays runtime must implement predict_normalized(...), returning "
                "(64, 8) normalized absolute action targets"
            )
        return runtime

    def predict(
        self,
        images,
        q,
        instruction,
        camera_metadata=None,
        image_history=None,
        gripper_position_m=None,
    ):
        language_embeddings, language_attention_mask = self.language.encode(instruction)
        if gripper_position_m is None or not math.isfinite(gripper_position_m):
            raise ModelInferenceError(
                "RDT mode requires observation field gripper_position_m for the 8-D state"
            )
        if image_history is None or len(image_history) != self.history_size:
            raise ModelInferenceError(
                "RDT mode requires two-frame image_history (oldest, current)"
            )
        ordered = []
        for frame in image_history:
            for name in self.view_order:
                ordered.append(None if frame is None else frame[name])

        normalized_state = self.contract.normalize_state(q, gripper_position_m)
        try:
            normalized_action = self.runtime.predict_normalized(
                images=ordered,
                state=normalized_state,
                language_embeddings=language_embeddings,
                language_attention_mask=language_attention_mask,
                camera_metadata=camera_metadata,
            )
        except Exception as exc:
            raise ModelInferenceError(f"ManiWays inference failed: {exc}") from exc
        targets = self.contract.denormalize_action(normalized_action)
        joints = targets[:, :7]
        if joints.shape[0] != self.horizon:
            raise ModelInferenceError(
                f"ManiWays runtime returned {joints.shape[0]} steps; expected {self.horizon}"
            )
        previous = np.asarray(q, dtype=np.float64)
        deltas = np.empty_like(joints)
        for index, target in enumerate(joints):
            deltas[index] = target - previous
            previous = target
        if not np.isfinite(deltas).all():
            raise ModelInferenceError("converted action deltas are non-finite")
        return np.column_stack((deltas, targets[:, 7])).tolist()


class PickCubeModel:
    """Adapter for the checkpoint-bound ManiWays PickCube runtime."""

    mode = "pickcube"
    action_semantics = "joint_delta_rad_plus_gripper"
    horizon = 64
    action_step_s = 0.05

    _VIEW_MAP = {
        "external": "front",
        "wrist": "wrist",
        "external_top": "left",
    }

    def __init__(self, model_config):
        self.device = model_config.get("device", "cuda:0")
        self.source_path = _resolve_config_path(model_config["source_path"])
        self.checkpoint_path = _resolve_config_path(model_config["checkpoint_path"])
        self.weights = model_config.get("weights", "ema")
        self.vision_path = model_config.get("vision_path")
        if self.vision_path:
            self.vision_path = _resolve_config_path(self.vision_path)
        self.training_artifacts = model_config.get("training_artifacts")
        if self.training_artifacts:
            self.training_artifacts = _resolve_config_path(self.training_artifacts)
        self.precision = model_config.get("precision", "fp32")
        self.next_seed = int(model_config.get("initial_seed", 0))
        self.reference_id = model_config.get("reference_id")
        self.style_source = model_config.get("style_source", "reference")
        if self.reference_id and (self.style_source not in ("reuse","reference")
                                  or model_config.get("style_z") is None):
            raise ModelConfigurationError("reference/reuse needs an encoded style_z and source")
        self.style_z = model_config.get("style_z")
        self.prior_seed = model_config.get("prior_seed")
        self.current_task_id = None
        self.task_initialized = False
        self.task_style_z = None
        self.lock = threading.Lock()
        self.policy = self._load_policy()
        self.native_image_size = tuple(
            getattr(self.policy, "native_image_size", (384, 384))
        )
        expected_instruction = self.policy.manifest.get("instruction")
        if not isinstance(expected_instruction, str) or not expected_instruction:
            raise ModelConfigurationError("PickCube checkpoint instruction is missing")
        configured = model_config.get("instruction")
        if configured is not None and configured != expected_instruction:
            raise ModelConfigurationError(
                "config/model.yaml instruction disagrees with the PickCube checkpoint: "
                f"{configured!r} != {expected_instruction!r}"
            )
        self.expected_instruction = expected_instruction
        self.horizon = 64

    def _load_policy(self):
        if not self.source_path.is_dir():
            raise ModelConfigurationError(
                f"PickCube inference source is missing: {self.source_path}"
            )
        if not self.checkpoint_path.is_dir():
            raise ModelConfigurationError(
                f"PickCube checkpoint is missing: {self.checkpoint_path}"
            )
        source = str(self.source_path)
        if source in sys.path:
            sys.path.remove(source)
        sys.path.insert(0, source)
        try:
            module = importlib.import_module("eval_sim.pickcube_policy")
        except ImportError as exc:
            raise ModelConfigurationError(
                f"PickCube inference dependencies are unavailable: {exc}"
            ) from exc
        policy_type = getattr(module, "PickCubePolicy", None)
        if not callable(getattr(policy_type, "from_pretrained", None)):
            raise ModelConfigurationError(
                "PickCube source must expose PickCubePolicy.from_pretrained"
            )
        options = {
            "weights": self.weights,
            "device": self.device,
            "precision": self.precision,
        }
        if self.vision_path:
            options["vision_path"] = self.vision_path
        if self.training_artifacts:
            options["training_artifacts"] = self.training_artifacts
        try:
            return policy_type.from_pretrained(self.checkpoint_path, **options)
        except Exception as exc:
            raise ModelConfigurationError(f"PickCube policy initialization failed: {exc}") from exc

    def _prepare_frames(self, frame):
        if not isinstance(frame, dict) or set(frame) != {"front", "left", "wrist"}:
            raise ModelInferenceError("PickCube requires front, left, and wrist images")
        prepared = {}
        for policy_view, protocol_view in self._VIEW_MAP.items():
            image = np.asarray(frame[protocol_view])
            if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
                raise ModelInferenceError(
                    f"PickCube camera {protocol_view} must be uint8 RGB"
                )
            if image.shape[:2] != self.native_image_size:
                image = self._training_view(image, protocol_view)
            prepared[policy_view] = np.ascontiguousarray(image)
        return prepared

    def _training_view(self, image, protocol_view):
        from pickcube_views import PickCubeViews
        try:
            return PickCubeViews.training_view(image, protocol_view, self.native_image_size)
        except ValueError as exc:
            raise ModelInferenceError(str(exc)) from exc

    @staticmethod
    def _absolute_h64(actions):
        values = np.asarray(actions, dtype=np.float64)
        if values.shape != (64, 8):
            raise ModelInferenceError(
                f"PickCube policy returned {values.shape}; expected (64, 8)"
            )
        if not np.isfinite(values).all():
            raise ModelInferenceError("PickCube policy returned non-finite actions")
        return values

    @staticmethod
    def _absolute_to_deltas(actions, q):
        values = PickCubeModel._absolute_h64(actions)
        targets = values[:, :7]
        previous = np.asarray(q, dtype=np.float64)
        deltas = np.empty_like(targets)
        for index, target in enumerate(targets):
            deltas[index] = target - previous
            previous = target
        return np.column_stack((deltas, values[:, 7])).tolist()

    def _reset_task(self, identity, probe_pair=None):
        options = {}
        if self.style_z is not None:
            options["style_z"] = self.style_z
        elif self.prior_seed is not None:
            options["prior_seed"] = int(self.prior_seed)
        action_seed = self.next_seed
        if probe_pair is not None:
            if options or not isinstance(probe_pair, tuple) or len(probe_pair) != 2 or any(
                    type(i) is not int or i not in (0, 1) for i in probe_pair):
                raise ValueError("seed probe requires autonomous prior and binary seed pair")
            action_seed, options["prior_seed"] = probe_pair
        self.policy.reset(action_seed, **options)
        self.probe_pair = probe_pair
        self.next_seed += 1
        self.current_task_id = identity
        self.task_initialized = True
        self.task_style_z = None

    def begin_task(self, task_id, *, probe_pair=None):
        """Initialize the policy, and with it style z, once per task."""
        if not isinstance(task_id, str) or not task_id:
            raise ModelInferenceError("PickCube requests require a task_id")
        with self.lock:
            if not self.task_initialized or task_id != self.current_task_id:
                self._reset_task(task_id, probe_pair)
            elif self.probe_pair != probe_pair:
                raise ValueError("seed pair changed within task")

    def _check_style(self):
        z = (getattr(self.policy, "style_state", None) or {}).get("z")
        if self.task_style_z is not None and z != self.task_style_z:
            raise ModelInferenceError("policy changed style z within one task")
        self.task_style_z = z

    def predict(
        self,
        images,
        q,
        instruction,
        camera_metadata=None,
        image_history=None,
        gripper_position_m=None,
        *, absolute_h64=False,
    ):
        if instruction != self.expected_instruction:
            raise ModelInferenceError(
                "PickCube checkpoint only supports the training instruction: "
                f"{self.expected_instruction}"
            )
        if gripper_position_m is None or not math.isfinite(gripper_position_m):
            raise ModelInferenceError(
                "PickCube mode requires a measured gripper_position_m"
            )
        if image_history is None or len(image_history) != 2:
            raise ModelInferenceError("PickCube mode requires two image-history frames")
        qpos = np.asarray([*q, gripper_position_m, gripper_position_m], dtype=np.float64)
        current = self._prepare_frames(images)
        # None keeps the policy's own mean-image background for missing history.
        previous = None if image_history[0] is None else self._prepare_frames(image_history[0])
        with self.lock:
            if not self.task_initialized:
                self._reset_task("__implicit_task__")
            try:
                actions = self.policy.predict(qpos, previous, current)
            except Exception as exc:
                raise ModelInferenceError(f"PickCube inference failed: {exc}") from exc
            self._check_style()
        if absolute_h64:
            return self._absolute_h64(actions).tolist()
        return self._absolute_to_deltas(actions, q)


def create_model(model_config=None):
    model_config = model_config or config("model")
    mode = model_config.get("mode", "mock")
    if mode == "mock":
        return VLAModel()
    if mode == "rdt":
        return ManiWaysRDTModel(model_config)
    if mode == "pickcube":
        pickcube = dict(model_config.get("pickcube", model_config))
        pickcube.setdefault("instruction", model_config.get("instruction"))
        return PickCubeModel(pickcube)
    raise ModelConfigurationError(f"unknown model mode: {mode}")
