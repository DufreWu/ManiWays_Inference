"""Independent Body Style V1 modules; contracts in docs/rdt170m_training_spec.md §7.

Compose PyTorch attention/distributions; external reference provenance is recorded in
docs/experiment_inventory.md. No RDT, dataset, FK or pretrained-backbone dependency.
All public masks use True=valid; PyTorch key_padding_mask is their inverse.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Independent, Normal, kl_divergence


def z_dropout_probability(style):
    value = (style or {}).get('z_dropout_probability', 0.)
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not 0 <= value <= 1
            or (value and not style.get('enabled'))):
        raise ValueError('z dropout requires enabled Style and a finite probability in [0, 1]')
    return float(value)


def _masked_tokens(tokens, valid_mask):
    if (tokens.ndim != 3 or not tokens.is_floating_point()
            or min(tokens.shape) == 0 or valid_mask.dtype != torch.bool
            or valid_mask.shape != tokens.shape[:2] or valid_mask.device != tokens.device):
        raise ValueError("Expected floating tokens [D,T,F] and bool True=valid mask [D,T] on the same device")
    if not valid_mask.any(dim=1).all():
        raise ValueError("Each demonstration/modality must have at least one valid token")
    clean = tokens.masked_fill(~valid_mask.unsqueeze(-1), 0)
    if not torch.isfinite(clean).all():
        raise ValueError("Valid tokens must be finite")
    return clean


def _time_encoding(length, hidden_dim, device):
    positions = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    frequencies = torch.exp(torch.arange(0, hidden_dim, 2, device=device, dtype=torch.float32)
                            * (-math.log(10000.0) / hidden_dim))
    angles = positions * frequencies
    encoding = torch.empty(length, hidden_dim, device=device, dtype=torch.float32)
    encoding[:, 0::2] = angles.sin()
    encoding[:, 1::2] = angles[:, :hidden_dim // 2].cos()
    return encoding


class AttentionPool(nn.Module):
    """One learnable query pools valid tokens into a single task representation."""

    def __init__(self, hidden_dim, num_heads, dropout=0.0):
        super().__init__()
        self.query = nn.Parameter(torch.empty(1, 1, hidden_dim))
        nn.init.normal_(self.query, std=0.02)
        self.attention = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, tokens, valid_mask):
        tokens = _masked_tokens(tokens, valid_mask)
        pooled, _ = self.attention(self.query.to(tokens.dtype).expand(tokens.shape[0], -1, -1), tokens, tokens,
                                   key_padding_mask=~valid_mask, need_weights=False)
        return self.norm(pooled[:, 0])


class _GaussianHead(nn.Module):
    def __init__(self, hidden_dim, latent_dim, logvar_bounds):
        super().__init__()
        lower, upper = logvar_bounds
        if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
            raise ValueError("logvar_bounds must be finite and increasing")
        self.logvar_bounds = (float(lower), float(upper))
        self.mean = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)

    def forward(self, features):
        # Keep distribution parameters FP32 even when the encoders run under AMP.
        with torch.autocast(device_type=features.device.type, enabled=False):
            features = features.float()
            mean = F.linear(features, self.mean.weight.float(), self.mean.bias.float())
            logvar = F.linear(features, self.logvar.weight.float(), self.logvar.bias.float())
            return mean, logvar.clamp(*self.logvar_bounds)


class JointPosterior(nn.Module):
    """Complete measured Q [D,T,7] -> one (mean, logvar) [D,L] per demonstration.

    encoder_type is 't' or 'st'. No resampling, temporal truncation or per-demo centering.
    Optional joint_min/max are fixed train bounds; omitting both keeps raw radians.
    """

    def __init__(self, encoder_type="t", *, hidden_dim=128, num_heads=4, latent_dim=16,
                 num_layers=None, dropout=0.1, norm_first=False, joint_min=None, joint_max=None,
                 logvar_bounds=(-10.0, 10.0)):
        super().__init__()
        if encoder_type not in ("t", "st"):
            raise ValueError("encoder_type must be 't' or 'st'")
        if hidden_dim <= 0 or num_heads <= 0 or hidden_dim % num_heads or latent_dim <= 0:
            raise ValueError("Positive dimensions required; hidden_dim must be divisible by num_heads")
        if type(norm_first) is not bool or not math.isfinite(dropout) or not 0 <= dropout < 1:
            raise ValueError("norm_first must be bool and dropout must be in [0,1)")
        if num_layers is None:
            num_layers = 4 if encoder_type == "t" else 2
        if not isinstance(num_layers, int) or isinstance(num_layers, bool) or num_layers <= 0:
            raise ValueError("num_layers must be a positive integer")
        self.encoder_type, self.hidden_dim, self.dropout = encoder_type, hidden_dim, float(dropout)
        offset, scale = torch.zeros(7), torch.ones(7)
        if (joint_min is None) != (joint_max is None):
            raise ValueError("Provide both joint_min and joint_max, or neither")
        if joint_min is not None:
            lower = torch.as_tensor(joint_min, dtype=torch.float32)
            upper = torch.as_tensor(joint_max, dtype=torch.float32)
            if (lower.shape != (7,) or upper.shape != (7,) or not torch.isfinite(lower).all()
                    or not torch.isfinite(upper).all() or (upper < lower).any()):
                raise ValueError("Joint bounds must be finite ordered seven-vectors")
            span = upper - lower
            offset = (lower + upper) / 2
            scale = torch.where(span > 0, 2 / span.clamp_min(torch.finfo(span.dtype).tiny), 0)
        self.register_buffer("joint_offset", offset)
        self.register_buffer("joint_scale", scale)

        def layer():
            return nn.TransformerEncoderLayer(hidden_dim, num_heads, dim_feedforward=4*hidden_dim,
                                              dropout=dropout, activation="gelu", batch_first=True,
                                              norm_first=norm_first)

        # Instantiate independently rather than cloning identically initialized layers.
        self.temporal_layers = nn.ModuleList([layer() for _ in range(num_layers)])
        if encoder_type == "t":
            self.frame_embed = nn.Linear(7, hidden_dim)
        else:
            self.value_embed = nn.Linear(1, hidden_dim)
            self.joint_embed = nn.Embedding(7, hidden_dim)
            nn.init.normal_(self.joint_embed.weight, std=0.02)
            self.spatial_layers = nn.ModuleList([layer() for _ in range(num_layers)])
        self.pool = AttentionPool(hidden_dim, num_heads, dropout)
        self.gaussian = _GaussianHead(hidden_dim, latent_dim, logvar_bounds)

    def forward(self, joints, valid_mask):
        joints = _masked_tokens(joints, valid_mask)
        if joints.shape[-1] != 7:
            raise ValueError("Posterior requires the seven measured arm joints in fixed order")
        joints = ((joints.float() - self.joint_offset) * self.joint_scale).masked_fill(
            ~valid_mask.unsqueeze(-1), 0)
        batch, length, _ = joints.shape
        positions = _time_encoding(length, self.hidden_dim, joints.device)
        if self.encoder_type == "t":
            tokens = self.frame_embed(joints)
            tokens = tokens + positions.to(tokens.dtype)
            for layer in self.temporal_layers:
                tokens = layer(tokens, src_key_padding_mask=~valid_mask)
            pooled = self.pool(tokens, valid_mask)
        else:
            tokens = self.value_embed(joints.unsqueeze(-1))
            tokens = tokens + self.joint_embed.weight.to(tokens.dtype) + positions[:, None, :].to(tokens.dtype)
            temporal_mask = ~valid_mask[:, None, :].expand(-1, 7, -1).reshape(batch*7, length)
            for spatial, temporal in zip(self.spatial_layers, self.temporal_layers):
                tokens = spatial(tokens.reshape(batch*length, 7, self.hidden_dim))
                tokens = tokens.reshape(batch, length, 7, self.hidden_dim).permute(0, 2, 1, 3)
                tokens = temporal(tokens.reshape(batch*7, length, self.hidden_dim),
                                  src_key_padding_mask=temporal_mask)
                tokens = tokens.reshape(batch, 7, length, self.hidden_dim).permute(0, 2, 1, 3)
            tokens = tokens.reshape(batch, length*7, self.hidden_dim)
            pooled = self.pool(tokens, valid_mask.repeat_interleave(7, dim=1))
        return self.gaussian(pooled)


def _mean_pool(tokens, valid_mask):
    clean = _masked_tokens(tokens, valid_mask).float()
    return clean.sum(dim=1) / valid_mask.sum(dim=1, keepdim=True)


class ConditionalGaussianPrior(nn.Module):
    """Initial c0 features only; backbone feature extraction belongs to the caller.

    image/lang tokens are [D,N,F], masks are bool True=valid, state is [D,state_dim].
    Defaults match the existing SigLIP/T5/native-state feature widths.
    """

    def __init__(self, *, image_dim=1152, lang_dim=4096, state_dim=128,
                 hidden_dim=256, latent_dim=16, logvar_bounds=(-10.0, 10.0)):
        super().__init__()
        if min(image_dim, lang_dim, state_dim, hidden_dim, latent_dim) <= 0:
            raise ValueError("Prior dimensions must be positive")
        self.image_dim, self.lang_dim, self.state_dim = image_dim, lang_dim, state_dim
        self.state_embed = nn.Sequential(nn.Linear(state_dim, hidden_dim), nn.GELU())
        self.fusion = nn.Sequential(nn.Linear(image_dim+lang_dim+hidden_dim, hidden_dim), nn.GELU(),
                                    nn.Linear(hidden_dim, hidden_dim), nn.GELU())
        self.gaussian = _GaussianHead(hidden_dim, latent_dim, logvar_bounds)

    def forward(self, image_tokens, image_mask, state, lang_tokens, lang_mask):
        image = _mean_pool(image_tokens, image_mask)
        language = _mean_pool(lang_tokens, lang_mask)
        if (image.shape[1] != self.image_dim or language.shape != (image.shape[0], self.lang_dim)
                or state.shape != (image.shape[0], self.state_dim)
                or not state.is_floating_point() or not torch.isfinite(state).all()):
            raise ValueError("Prior feature widths/batches or finite initial state do not match")
        features = torch.cat((image, self.state_embed(state.float()), language), dim=-1)
        return self.gaussian(self.fusion(features))


def _normal(mean, logvar):
    if (mean.ndim != 2 or mean.shape != logvar.shape or min(mean.shape) == 0
            or not mean.is_floating_point() or not logvar.is_floating_point()
            or mean.device != logvar.device or not torch.isfinite(mean).all()
            or not torch.isfinite(logvar).all()):
        raise ValueError("Expected finite Gaussian mean/logvar [D,L] on the same device")
    return Independent(Normal(mean.float(), (0.5*logvar.float()).exp()), 1)


def sample_gaussian(mean, logvar, *, noise=None):
    """FP32 reparameterized sample; retains gradients to both distribution heads."""
    with torch.autocast(device_type=mean.device.type, enabled=False):
        distribution = _normal(mean, logvar)
        if noise is None:
            return distribution.rsample()
        if noise.shape != mean.shape or noise.device != mean.device or not torch.isfinite(noise).all():
            raise ValueError("Gaussian noise must match mean shape/device and be finite")
        return distribution.mean + distribution.base_dist.scale * noise.float()


def diagonal_gaussian_kl(q_mean, q_logvar, p_mean, p_logvar, *, reduction="mean"):
    """FP32 KL(q||p); mean sums latent dimensions, none returns [D], dimensions [D,L]."""
    if reduction not in ("mean", "none", "dimensions") or q_mean.shape != p_mean.shape or q_mean.device != p_mean.device:
        raise ValueError("KL requires matching demo/latent shapes/devices and a supported reduction")
    with torch.autocast(device_type=q_mean.device.type, enabled=False):
        q, p = _normal(q_mean, q_logvar), _normal(p_mean, p_logvar)
        if reduction == "dimensions":
            return kl_divergence(q.base_dist, p.base_dist)
        values = kl_divergence(q, p)
        return values.mean() if reduction == "mean" else values


def posterior_spread_loss(logvar, budget, *, reduction="mean"):
    """Soft budget on same-demo RMS sqrt(2 tr(Sigma)); no random draws or mean loss."""
    if (logvar.ndim != 2 or min(logvar.shape) == 0 or not logvar.is_floating_point()
            or not torch.isfinite(logvar).all() or reduction not in ("mean", "none")
            or isinstance(budget, bool) or not isinstance(budget, (int, float))
            or not math.isfinite(budget) or budget <= 0):
        raise ValueError("Spread requires finite logvar [D,L] and a fixed positive RMS budget")
    with torch.autocast(device_type=logvar.device.type, enabled=False):
        # Log-space trace avoids sqrt(0) backward when very small variances underflow.
        rms = (.5 * (math.log(2) + torch.logsumexp(logvar.float(), dim=-1))).exp()
        values = (rms - budget).clamp_min(0).square()
        return values.mean() if reduction == "mean" else values


def action_focus_settings(loss):
    """Optional V4 configuration; absent/one weight preserves the original path."""
    weight = loss.get("action_focus_weight", 1.)
    if (isinstance(weight, bool) or not isinstance(weight, (int, float))
            or not math.isfinite(weight) or weight < 1):
        raise ValueError("action_focus_weight must be finite and >= 1")
    if weight == 1:
        return None
    names = ("action_focus_snr_max", "action_focus_elbow_begin", "action_focus_elbow_end")
    values = [loss.get(name) for name in names]
    if (any(isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) for value in values)
            or values[0] <= 0 or not 0 <= values[1] < values[2] <= 1):
        raise ValueError("Action focus needs positive SNR and 0 <= elbow_begin < elbow_end <= 1")
    return dict(zip(("weight", "snr_max", "elbow_begin", "elbow_end"), (weight, *values)))


def focused_action_loss(prediction, target, early_mask, signal_power, settings):
    """V4: reweight native full-chunk MSE; no mask of time/dimensions or new RNG."""
    if (prediction.shape != target.shape or prediction.ndim != 3
            or early_mask.dtype != torch.bool or early_mask.shape != (len(target),)
            or early_mask.device != prediction.device or signal_power.shape != early_mask.shape
            or signal_power.device != prediction.device or not torch.isfinite(signal_power).all()
            or (signal_power < 0).any() or (signal_power > 1).any()):
        raise ValueError("Action focus needs matching chunks, bool early mask and scheduler alpha_bar")
    with torch.autocast(device_type=prediction.device.type, enabled=False):
        per_chunk = (prediction.float() - target.float()).square().mean(dim=(1, 2))
        raw = per_chunk.mean()
        alpha = signal_power.detach().float()
        snr = alpha / (1 - alpha).clamp_min(torch.finfo(torch.float32).tiny)
        high_noise = snr <= settings["snr_max"]
        selected = early_mask & high_noise
        weights = 1 + (settings["weight"] - 1) * selected.float()
        weighted = (per_chunk * weights).sum() / weights.sum()
        statistics = {"action_loss_unweighted": raw.detach(),
                      "action_early_fraction": early_mask.float().mean().detach(),
                      "action_high_noise_fraction": high_noise.float().mean().detach(),
                      "action_focus_fraction": selected.float().mean().detach(),
                      "action_focus_count": selected.sum().float().detach(),
                      "action_weight_mean": weights.mean().detach()}
        for name, mask in (("focus", selected), ("other", ~selected)):
            if mask.any():
                statistics[f"action_{name}_mse"] = per_chunk[mask].mean().detach()
        return weighted, statistics


def body_kappa_multiplier(style):
    value = style["loss"].get("body_kappa_multiplier", 1.)
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value <= 0):
        raise ValueError("BodyDiff kappa multiplier must be finite and positive")
    return float(value)


def effective_body_kappa(style):
    value = float(style["calibration"]["alpha"]) * body_kappa_multiplier(style)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Effective BodyDiff kappa must be finite and positive")
    return value


def body_difference_loss(means, pairs, targets, alpha):
    """Posterior-side raw stress; an empty batch-local pair set contributes zero."""
    if (pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype != torch.long
            or targets.shape != (len(pairs),) or not math.isfinite(alpha) or alpha <= 0
            or (pairs < 0).any() or (pairs >= len(means)).any() or (pairs[:, 0] == pairs[:, 1]).any()
            or not torch.isfinite(targets).all() or (targets < 0).any()):
        raise ValueError("BodyDiff needs distinct valid demo pairs, fixed nonnegative targets and positive alpha")
    with torch.autocast(device_type=means.device.type, enabled=False):
        if len(pairs) == 0:
            return means.float().sum()*0
        distances = torch.linalg.vector_norm(means.float()[pairs[:, 0]]-means.float()[pairs[:, 1]], dim=-1)
        return (distances-float(alpha)*targets.detach().float()).square().mean()
