"""HTTP benchmark adapter for the unmodified standard RDT-1B checkpoint."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import threading

import numpy as np
import torch
import yaml

from common import ROOT, config


class StandardRDTModel:
    """Run standard RDT with the A033 robot contract for offline comparison."""

    mode = "standard-rdt-1b"
    action_semantics = "joint_delta_rad_plus_gripper"
    horizon = 64
    action_step_s = 0.05

    def __init__(self, benchmark_config: dict | None = None):
        cfg = benchmark_config or yaml.safe_load(
            (ROOT / "config" / "model_standard_rdt.yaml").read_text()
        )
        root = Path(cfg["checkpoint_path"])
        reference = Path(cfg.get("reference_checkpoint", "/home/tiers/models/rdt/A033_real_R5/checkpoint-12000"))
        runtime_root = ROOT / "server" / "maniways_rdt" / "inference"
        source = str(runtime_root.resolve())
        if source not in sys.path:
            sys.path.insert(0, source)

        from data.hdf5_pickcube_dataset import PickCubeNormalization, STATE_INDICES
        from models.multimodal_encoder.siglip_encoder import SiglipVisionTower
        from models.rdt_runner import RDTRunner

        architecture = json.loads((root / "config.json").read_text())
        # Hub exports may nest RDTRunner's config argument under "config".
        runner_config = architecture.get("config", architecture)
        if (architecture["action_dim"] != 128 or architecture["pred_horizon"] != 64
                or runner_config.get("body_style", {}).get("enabled")):
            raise ValueError("expected standard RDT H64 with 128 unified dimensions")
        weights = root / "model.safetensors"
        if not weights.is_file():
            weights = root / "pytorch_model.bin"
        if not weights.is_file():
            raise FileNotFoundError(f"Missing model.safetensors or pytorch_model.bin under {root}")
        training = yaml.safe_load(
            (reference / "data_contract" / "training_config.yaml").read_text()
        )
        manifest = json.loads(
            (reference / "data_contract" / "manifest.json").read_text()
        )
        self.expected_instruction = manifest["instruction"]
        self.normalizer = PickCubeNormalization(manifest["normalization"])
        self.state_indices = list(STATE_INDICES)
        self.device = torch.device(cfg["inference"]["device"])
        self.dtype = getattr(torch, cfg["inference"]["dtype"])
        self.lock = threading.Lock()
        self.seed = 0

        vision_path = training["arguments"]["pretrained_vision_encoder_name_or_path"]
        configured_vision = cfg.get("inference", {}).get("vision_path")
        if configured_vision:
            vision_path = configured_vision
        candidates = [
            Path(vision_path).expanduser(),
            Path(config("model")["vision"]["model_id"]).expanduser(),
            reference.parent / "encoders" / "siglip-so400m-patch14-384",
        ]
        vision_files = ("config.json", "preprocessor_config.json", "model.safetensors")
        local_vision = next(
            (path for path in candidates if path.is_dir()
             and all((path / name).is_file() for name in vision_files)),
            None,
        )
        if local_vision is None:
            searched = ", ".join(str(path) for path in candidates)
            raise ValueError(f"Standard RDT benchmark requires a local SigLIP snapshot; searched: {searched}")
        vision_path = str(local_vision.resolve())
        self.vision = SiglipVisionTower(vision_path, args=None).to(
            self.device, dtype=self.dtype
        ).eval().requires_grad_(False)
        self.processor = self.vision.image_processor
        self.native_image_size = (
            int(self.processor.size["height"]),
            int(self.processor.size["width"]),
        )

        self.model = RDTRunner(
            action_dim=int(architecture["action_dim"]),
            pred_horizon=int(architecture["pred_horizon"]),
            config=runner_config,
            lang_token_dim=int(architecture["lang_token_dim"]),
            img_token_dim=int(architecture["img_token_dim"]),
            state_token_dim=int(architecture["state_token_dim"]),
            max_lang_cond_len=int(architecture["max_lang_cond_len"]),
            img_cond_len=int(architecture["img_cond_len"]),
            lang_pos_embed_config=architecture.get("lang_pos_embed_config"),
            img_pos_embed_config=architecture.get("img_pos_embed_config"),
            dtype=self.dtype,
        )
        if weights.suffix == ".safetensors":
            from safetensors.torch import load_file
            state = load_file(str(weights), device="cpu")
        else:
            state = torch.load(weights, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        self.model.load_state_dict(state, strict=True)
        del state
        self.model.to(self.device, dtype=self.dtype).eval().requires_grad_(False)

        language = torch.load(
            reference / "data_contract" / "language.pt",
            map_location="cpu",
            weights_only=True,
        )
        if language.get("instruction") != self.expected_instruction:
            raise ValueError("Standard RDT benchmark language contract mismatch")
        self.language = language["embeddings"].unsqueeze(0).to(
            self.device, dtype=self.dtype
        )
        self.language_mask = torch.ones(
            self.language.shape[:2], dtype=torch.bool, device=self.device
        )
        self.action_mask = torch.zeros(
            1, 1, int(architecture["action_dim"]), device=self.device, dtype=self.dtype
        )
        self.action_mask[..., self.state_indices] = 1
        self.frequency = torch.tensor([20.0], device=self.device, dtype=self.dtype)

    def _image_history(self, frames):
        from PIL import Image

        height, width = self.native_image_size
        background = tuple(int(value * 255) for value in self.processor.image_mean)
        pixels = []
        for frame in frames:
            for name in ("front", "wrist", "left"):
                if frame is None:  # missing history: training-time mean image
                    pixels.append(self.processor.preprocess(
                        Image.new("RGB", (width, height), background),
                        return_tensors="pt")["pixel_values"][0])
                    continue
                image = np.asarray(frame[name])
                if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                    raise ValueError(f"invalid RGB camera frame: {name}")
                source = Image.fromarray(image).convert("RGB")
                if source.size != (width, height):
                    side = max(source.size)
                    square = Image.new("RGB", (side, side), background)
                    square.paste(source, ((side - source.width) // 2, (side - source.height) // 2))
                    source = square.resize((width, height), Image.Resampling.BILINEAR)
                pixels.append(
                    self.processor.preprocess(source, return_tensors="pt")["pixel_values"][0]
                )
        return torch.stack(pixels).to(self.device, dtype=self.dtype)

    @torch.inference_mode()
    def predict(self, images, q, instruction, camera_metadata=None, image_history=None, gripper_position_m=None):
        del camera_metadata
        if instruction != self.expected_instruction:
            raise ValueError(
                "Standard RDT benchmark only supports the A033 comparison instruction: "
                f"{self.expected_instruction}"
            )
        if image_history is None or len(image_history) != 2:
            raise ValueError("Standard RDT benchmark requires two image-history frames")
        if gripper_position_m is None or not math.isfinite(gripper_position_m):
            raise ValueError("Standard RDT benchmark requires gripper_position_m")

        qpos = np.asarray([*q, gripper_position_m, gripper_position_m], dtype=np.float64)
        state = torch.from_numpy(self.normalizer.encode_state(qpos)).reshape(1, 1, 128)
        state = state.to(self.device, dtype=self.dtype)
        pixels = self._image_history(image_history)
        with self.lock:
            generator = torch.Generator(device=self.device).manual_seed(self.seed)
            self.seed += 1
            image_tokens = self.vision(pixels).reshape(1, -1, self.vision.hidden_size)
            normalized = self.model.predict_action(
                self.language,
                self.language_mask,
                image_tokens,
                state,
                self.action_mask,
                self.frequency,
                generator=generator,
            )[0].float().cpu().numpy()
        actions = self.normalizer.decode_action(normalized)
        if actions.shape != (64, 8) or not np.isfinite(actions).all():
            raise ValueError("Standard RDT benchmark produced invalid physical actions")

        previous = np.asarray(q, dtype=np.float64)
        deltas = np.empty((64, 7), dtype=np.float64)
        for index, target in enumerate(actions[:, :7]):
            deltas[index] = target - previous
            previous = target
        return np.column_stack((deltas, actions[:, 7])).tolist()
