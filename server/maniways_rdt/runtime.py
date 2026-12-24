"""ManiWays-specific runtime for the A028-K4 RDT checkpoint.

The package augments the public RDT backbone with the posterior/prior body-style
modules that are present in the checkpoint.  The checkpoint is loaded with
strict key matching, so an upstream RDT model cannot silently discard the 76
checkpoint-specific tensors.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


_BODY_KEYS = ("posterior", "prior", "style_projection")
_STATE_INDICES = (0, 1, 2, 3, 4, 5, 6, 10)


class AttentionPool(nn.Module):
    """Single-query attention pool used by the body-style posterior."""

    def __init__(self, hidden_dim: int, num_heads: int):
        super().__init__()
        self.query = nn.Parameter(torch.empty(1, 1, hidden_dim))
        self.attention = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=0.0, batch_first=True
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        query = self.query.expand(tokens.shape[0], -1, -1)
        pooled, _ = self.attention(query, tokens, tokens, need_weights=False)
        return self.norm(pooled.squeeze(1))


class GaussianHead(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int):
        super().__init__()
        self.mean = nn.Linear(input_dim, latent_dim)
        self.logvar = nn.Linear(input_dim, latent_dim)

    def forward(self, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.mean(value), self.logvar(value)


class BodyPosterior(nn.Module):
    """Spatio-temporal joint trajectory encoder.

    This module is primarily a training-time posterior, but it is instantiated
    and loaded at runtime to preserve the exact 76-key checkpoint contract.
    """

    def __init__(self, architecture: dict[str, Any]):
        super().__init__()
        cfg = architecture["body_style"]
        posterior = cfg["posterior"]
        hidden_dim = int(posterior["hidden_dim"])
        num_heads = int(posterior["num_heads"])
        layer_count = int(posterior.get("num_layers") or 2)
        self.joint_scale = nn.Parameter(torch.empty(7))
        self.joint_offset = nn.Parameter(torch.empty(7))
        self.joint_embed = nn.Embedding(7, hidden_dim)
        self.value_embed = nn.Linear(1, hidden_dim)
        layer_args = dict(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=float(posterior.get("dropout", 0.0)),
            activation="gelu",
            batch_first=True,
            norm_first=bool(posterior.get("norm_first", False)),
        )
        self.spatial_layers = nn.ModuleList(
            nn.TransformerEncoderLayer(**layer_args) for _ in range(layer_count)
        )
        self.temporal_layers = nn.ModuleList(
            nn.TransformerEncoderLayer(**layer_args) for _ in range(layer_count)
        )
        self.pool = AttentionPool(hidden_dim, num_heads)
        self.gaussian = GaussianHead(hidden_dim, int(cfg["latent_dim"]))


class BodyPrior(nn.Module):
    """Conditional body-style prior used during inference."""

    def __init__(self, architecture: dict[str, Any]):
        super().__init__()
        cfg = architecture["body_style"]
        hidden_dim = int(cfg["prior"]["hidden_dim"])
        latent_dim = int(cfg["latent_dim"])
        self.state_embed = nn.Sequential(nn.Linear(128, hidden_dim))
        fusion_input = hidden_dim + int(architecture["img_token_dim"]) + int(
            architecture["lang_token_dim"]
        )
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.gaussian = GaussianHead(hidden_dim, latent_dim)

    def mean(self, state: torch.Tensor, image: torch.Tensor, language: torch.Tensor):
        features = torch.cat(
            (self.state_embed(state), image.mean(dim=1), language.mean(dim=1)), dim=-1
        )
        mean, _ = self.gaussian(self.fusion(features))
        return mean


class ManiWaysPolicy(nn.Module):
    """Strictly-loaded policy with the public RDT and ManiWays additions."""

    def __init__(self, rdt_runner: nn.Module, architecture: dict[str, Any]):
        super().__init__()
        # Reusing the module attributes preserves every original checkpoint key.
        self.model = rdt_runner.model
        self.lang_adaptor = rdt_runner.lang_adaptor
        self.img_adaptor = rdt_runner.img_adaptor
        self.state_adaptor = rdt_runner.state_adaptor
        self.posterior = BodyPosterior(architecture)
        self.prior = BodyPrior(architecture)
        self.style_projection = nn.Linear(
            int(architecture["body_style"]["latent_dim"]),
            int(architecture["rdt"]["hidden_size"]),
        )
        self.pred_horizon = int(architecture["pred_horizon"])
        self.action_dim = int(architecture["action_dim"])
        self.num_inference_timesteps = int(
            architecture["noise_scheduler"]["num_inference_timesteps"]
        )
        self.prediction_type = architecture["noise_scheduler"]["prediction_type"]
        self.noise_scheduler_sample = rdt_runner.noise_scheduler_sample

    def adapt_conditions(self, lang_tokens, img_tokens, state_tokens):
        return (
            self.lang_adaptor(lang_tokens),
            self.img_adaptor(img_tokens),
            self.state_adaptor(state_tokens),
        )

    def _body_forward(
        self,
        x: torch.Tensor,
        frequency: torch.Tensor,
        timestep: torch.Tensor,
        language: torch.Tensor,
        image: torch.Tensor,
        language_mask: torch.Tensor,
        style: torch.Tensor,
    ) -> torch.Tensor:
        """RDT forward with the projected style as a cross-attention token."""
        model = self.model
        timestep = model.t_embedder(timestep).unsqueeze(1)
        frequency = model.freq_embedder(frequency).unsqueeze(1)
        if timestep.shape[0] == 1:
            timestep = timestep.expand(x.shape[0], -1, -1)
        x = torch.cat((timestep, frequency, x), dim=1) + model.x_pos_embed

        language = language + model.lang_cond_pos_embed[:, : language.shape[1]]
        image = image + model.img_cond_pos_embed
        conditions = (language, image)
        masks = (language_mask, None)
        for index, block in enumerate(model.blocks):
            condition = torch.cat((conditions[index % 2], style), dim=1)
            mask = masks[index % 2]
            if mask is not None:
                mask = torch.cat(
                    (mask, torch.ones((mask.shape[0], 1), dtype=torch.bool, device=mask.device)),
                    dim=1,
                )
            x = block(x, condition, mask)
        return model.final_layer(x)[:, -self.pred_horizon :]

    def _prototype_forward(
        self,
        x: torch.Tensor,
        frequency: torch.Tensor,
        timestep: torch.Tensor,
        language: torch.Tensor,
        image: torch.Tensor,
        language_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Public RDT forward path without ManiWays body-style conditioning."""
        model = self.model
        timestep = model.t_embedder(timestep).unsqueeze(1)
        frequency = model.freq_embedder(frequency).unsqueeze(1)
        if timestep.shape[0] == 1:
            timestep = timestep.expand(x.shape[0], -1, -1)
        x = torch.cat((timestep, frequency, x), dim=1) + model.x_pos_embed
        language = language + model.lang_cond_pos_embed[:, : language.shape[1]]
        image = image + model.img_cond_pos_embed
        conditions = (language, image)
        masks = (language_mask, None)
        for index, block in enumerate(model.blocks):
            x = block(x, conditions[index % 2], masks[index % 2])
        return model.final_layer(x)[:, -self.pred_horizon :]

    @torch.no_grad()
    def predict_action(
        self,
        *,
        state_128: torch.Tensor,
        language_embeddings: torch.Tensor,
        language_attention_mask: torch.Tensor,
        image_embeddings: torch.Tensor,
        control_frequency: float,
        action_mask: torch.Tensor,
        prototype: bool = False,
    ) -> torch.Tensor:
        state_input = state_128
        state_tokens = torch.cat((state_input, action_mask), dim=2)
        language, image, state_tokens = self.adapt_conditions(
            language_embeddings, image_embeddings, state_tokens
        )

        language_mask = language_attention_mask
        language_pool = (
            (language_embeddings * language_mask.unsqueeze(-1)).sum(dim=1)
            / language_mask.sum(dim=1, keepdim=True).clamp_min(1)
        )
        language_mean = language_pool.unsqueeze(1)
        body_latent = self.prior.mean(state_128.squeeze(1), image_embeddings, language_mean)
        style = self.style_projection(body_latent).unsqueeze(1)

        action_mask_full = action_mask.expand(-1, self.pred_horizon, -1)
        noisy_action = torch.randn(
            (state_tokens.shape[0], self.pred_horizon, self.action_dim),
            dtype=state_tokens.dtype,
            device=state_tokens.device,
        )
        self.noise_scheduler_sample.set_timesteps(self.num_inference_timesteps)
        frequencies = torch.full(
            (state_tokens.shape[0],),
            control_frequency,
            dtype=state_tokens.dtype,
            device=state_tokens.device,
        )
        for step in self.noise_scheduler_sample.timesteps:
            actions = torch.cat((noisy_action, action_mask_full), dim=2)
            action_tokens = self.state_adaptor(actions)
            trajectory = torch.cat((state_tokens, action_tokens), dim=1)
            timestep = step.unsqueeze(0).to(state_tokens.device)
            if prototype:
                model_output = self._prototype_forward(
                    trajectory, frequencies, timestep, language, image, language_mask
                )
            else:
                model_output = self._body_forward(
                    trajectory, frequencies, timestep, language, image, language_mask, style
                )
            noisy_action = self.noise_scheduler_sample.step(
                model_output, step, noisy_action
            ).prev_sample.to(state_tokens.dtype)
        return (noisy_action * action_mask_full)[:, :, list(_STATE_INDICES)]


class ManiWaysRuntime:
    def __init__(
        self,
        *,
        checkpoint_path: Path,
        weights_path: Path,
        architecture: dict[str, Any],
        device: str,
        dtype: str,
        manifest: dict[str, Any],
        runtime_mode: str = "strict",
    ):
        try:
            from models.rdt_runner import RDTRunner
            from safetensors.torch import load_file
            from transformers import SiglipImageProcessor, SiglipVisionModel
        except ImportError as exc:
            raise RuntimeError(
                "cannot import the public RDT backbone or runtime dependencies; "
                "set implementation.source_path to the RoboticsDiffusionTransformer root"
            ) from exc

        self.device = torch.device(device)
        self.dtype = getattr(torch, dtype)
        self.manifest = manifest
        self.runtime_mode = runtime_mode
        if self.runtime_mode not in ("strict", "prototype"):
            raise ValueError(f"unsupported runtime mode: {self.runtime_mode}")
        self.control_frequency = float(manifest["control_frequency_hz"])
        rdt = RDTRunner(
            action_dim=int(architecture["action_dim"]),
            pred_horizon=int(architecture["pred_horizon"]),
            config=architecture,
            lang_token_dim=int(architecture["lang_token_dim"]),
            img_token_dim=int(architecture["img_token_dim"]),
            state_token_dim=int(architecture["state_token_dim"]),
            max_lang_cond_len=int(architecture["max_lang_cond_len"]),
            img_cond_len=int(architecture["img_cond_len"]),
            lang_pos_embed_config=architecture.get("lang_pos_embed_config"),
            img_pos_embed_config=architecture.get("img_pos_embed_config"),
            dtype=self.dtype,
        )
        self.policy = ManiWaysPolicy(rdt, architecture)
        tensors = load_file(str(weights_path), device="cpu")
        result = self.policy.load_state_dict(tensors, strict=self.runtime_mode == "strict")
        if self.runtime_mode == "strict" and (result.missing_keys or result.unexpected_keys):
            raise RuntimeError("checkpoint did not load with an exact key match")
        custom = [key for key in tensors if any(key.startswith(prefix) for prefix in _BODY_KEYS)]
        if self.runtime_mode == "strict" and len(custom) != 76:
            raise RuntimeError(f"expected 76 body-style tensors, found {len(custom)}")
        self.loaded_weight_count = len(tensors)
        self.loaded_body_weight_count = len(custom)

        vision_path = checkpoint_path.parent / "encoders" / "siglip-so400m-patch14-384"
        self.image_processor = SiglipImageProcessor.from_pretrained(
            vision_path, local_files_only=True
        )
        self.vision_model = SiglipVisionModel.from_pretrained(
            vision_path, local_files_only=True, torch_dtype=self.dtype
        ).eval().to(self.device)
        self.policy = self.policy.to(self.device, dtype=self.dtype).eval()

    def _preprocess_images(self, images: list[Any]) -> torch.Tensor:
        from PIL import Image

        background = tuple(int(value * 255) for value in self.image_processor.image_mean)
        processed = []
        for value in images:
            if value is None:  # missing history: training-time mean image
                value = Image.new("RGB", (384, 384), background)
            image = value if isinstance(value, Image.Image) else Image.fromarray(np.asarray(value))
            image = image.convert("RGB")
            width, height = image.size
            if width != height:
                side = max(width, height)
                square = Image.new("RGB", (side, side), background)
                square.paste(image, ((side - width) // 2, (side - height) // 2))
                image = square
            processed.append(
                self.image_processor.preprocess(image, return_tensors="pt")["pixel_values"][0]
            )
        if len(processed) != 6:
            raise ValueError(f"expected six history/camera images, got {len(processed)}")
        return torch.stack(processed).to(self.device, dtype=self.dtype)

    @torch.inference_mode()
    def predict_normalized(
        self,
        *,
        images,
        state,
        language_embeddings,
        language_attention_mask,
        camera_metadata=None,
    ) -> np.ndarray:
        del camera_metadata
        pixels = self._preprocess_images(list(images))
        image_embeddings = self.vision_model(pixel_values=pixels).last_hidden_state
        image_embeddings = image_embeddings.reshape(1, -1, image_embeddings.shape[-1])

        state_tensor = torch.as_tensor(state, device=self.device, dtype=self.dtype)
        if state_tensor.shape != (8,):
            raise ValueError(f"state must have shape (8,), got {tuple(state_tensor.shape)}")
        state_128 = torch.zeros((1, 1, 128), device=self.device, dtype=self.dtype)
        state_128[0, 0, list(_STATE_INDICES)] = state_tensor
        action_mask = torch.zeros((1, 1, 128), device=self.device, dtype=self.dtype)
        action_mask[0, 0, list(_STATE_INDICES)] = 1

        language = torch.as_tensor(
            language_embeddings, device=self.device, dtype=self.dtype
        )
        if language.ndim == 2:
            language = language.unsqueeze(0)
        mask = torch.as_tensor(language_attention_mask, device=self.device, dtype=torch.bool)
        if mask.ndim == 1:
            mask = mask.unsqueeze(0)
        result = self.policy.predict_action(
            state_128=state_128,
            language_embeddings=language,
            language_attention_mask=mask,
            image_embeddings=image_embeddings,
            control_frequency=self.control_frequency,
            action_mask=action_mask,
            prototype=self.runtime_mode == "prototype",
        )
        output = result.squeeze(0).float().cpu().numpy()
        if output.shape != (64, 8) or not np.isfinite(output).all():
            raise RuntimeError(f"runtime produced invalid normalized output shape/value: {output.shape}")
        return output


def create_runtime(
    *,
    checkpoint_path,
    weights_path,
    architecture,
    training_config,
    manifest,
    language_artifact,
    device,
    dtype,
    runtime_mode="strict",
):
    """Create the checkpoint-specific runtime required by ``server.vla_model``."""
    del training_config, language_artifact
    if not architecture.get("body_style", {}).get("enabled"):
        raise RuntimeError("A028-K4 body-style architecture is not enabled")
    return ManiWaysRuntime(
        checkpoint_path=Path(checkpoint_path),
        weights_path=Path(weights_path),
        architecture=architecture,
        manifest=manifest,
        device=device,
        dtype=dtype,
        runtime_mode=runtime_mode,
    )
