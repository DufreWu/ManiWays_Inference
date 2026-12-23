"""Independent, recorded inference streams; never used by training."""

import hashlib
import math
from numbers import Integral


def validate_action_seed(seed):
    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**64:
        raise ValueError("Action seed must be an integer in [0, 2**64)")
    return int(seed)


def validate_action_seeds(seeds, repeats):
    if not isinstance(seeds, list) or len(seeds) != repeats:
        raise ValueError("Explicit action seeds must contain exactly one seed per requested repeat")
    values = [validate_action_seed(seed) for seed in seeds]
    if len(set(values)) != len(values):
        raise ValueError("Explicit action seeds must be distinct")
    return values


def validate_prior_seed(seed):
    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**64:
        raise ValueError("Prior seed must be an integer in [0, 2**64)")
    return int(seed)


def prior_seed_for(action_seed):
    if isinstance(action_seed, bool) or not isinstance(action_seed, Integral):
        raise ValueError("Action seed must be an integer")
    return int.from_bytes(hashlib.sha256(f"prior-v1:{int(action_seed)}".encode()).digest()[:8], "little")


def tensor_sha256(value):
    import torch
    return hashlib.sha256(value.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def validate_post_first_noise_scale(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Post-first noise scale must be finite and in [0, 1]")
    return float(value)


class ActionSampler:
    """One private action stream per task; each native initial noise is recorded.

    A failed prediction requires a fresh reset, rather than silently continuing
    from a partly consumed stream. The registered DPM solver is deterministic
    after its initial noise; a different sampler requires a new audit contract.
    """

    def __init__(self, seed, device, *, post_first_noise_scale=1.0):
        import torch
        self.seed = validate_action_seed(seed)
        self.post_first_noise_scale = validate_post_first_noise_scale(post_first_noise_scale)
        self.generator = torch.Generator(device=device).manual_seed(self.seed)
        self.draws, self.last_draw, self.failed = 0, None, False

    @property
    def state(self):
        return dict(seed=self.seed, draws=self.draws, failed=self.failed,
                    last_draw=None if self.last_draw is None else dict(self.last_draw))

    def predict_action(self, model, *args, **kwargs):
        if self.failed:
            raise ValueError("Reset the action stream after a failed prediction")
        if model.training or model.noise_scheduler_sample.config.algorithm_type != "dpmsolver++":
            raise ValueError("Audited action sampling requires eval mode and deterministic dpmsolver++")
        before = self.generator.get_state()
        self.last_draw = None
        scale = 1.0 if self.draws == 0 else self.post_first_noise_scale

        def observe(noise):
            if self.last_draw is not None:
                raise ValueError("Expected exactly one initial action-noise draw per prediction")
            self.last_draw = dict(version=1, seed=self.seed, draw_index=self.draws,
                device=str(noise.device), dtype=str(noise.dtype), noise_shape=list(noise.shape),
                noise_sha256=tensor_sha256(noise), rng_before_sha256=tensor_sha256(before),
                rng_after_sha256=tensor_sha256(self.generator.get_state()), completed=False)
            if self.post_first_noise_scale != 1:
                self.last_draw.update(initial_noise_scale=scale,
                    effective_noise_sha256=tensor_sha256(noise if scale == 1 else noise * scale))
            self.draws += 1

        try:
            output = model.predict_action(*args, **kwargs, generator=self.generator, noise_observer=observe,
                                          **({"initial_noise_scale": scale} if scale != 1 else {}))
            if self.last_draw is None or self.last_draw["rng_after_sha256"] != tensor_sha256(self.generator.get_state()):
                raise ValueError("Action sampler used an unrecorded random draw")
            self.last_draw["completed"] = True
            return output
        except BaseException:
            self.failed = True
            raise


class PriorSampler:
    """A private device generator; seed and draw records identify each sample.

    normal_ matches Normal.rsample's native FP32 epsilon generation, including
    the previously used prior-v1/fork_rng wrapper, without touching global RNGs.
    """

    def __init__(self, seed, device):
        import torch
        self.seed = validate_prior_seed(seed)
        self.generator = torch.Generator(device=device).manual_seed(self.seed)
        self.device = self.generator.device
        self.draws = 0
        self.last_draw = None

    def sample(self, mean, logvar):
        import torch
        from models.body_style import sample_gaussian
        if mean.device != self.device:
            raise ValueError("Prior distribution and private generator must use the same device")
        before = self.generator.get_state()
        try:
            noise = torch.empty(mean.shape, device=self.device, dtype=torch.float32).normal_(generator=self.generator)
            value = sample_gaussian(mean, logvar, noise=noise)
        except BaseException:
            self.generator.set_state(before)
            raise
        self.last_draw = dict(version=1, seed=self.seed, draw_index=self.draws, device=str(self.device),
                              noise_shape=list(noise.shape), noise_sha256=tensor_sha256(noise),
                              rng_before_sha256=tensor_sha256(before),
                              rng_after_sha256=tensor_sha256(self.generator.get_state()))
        self.draws += 1
        return value


class PosteriorSampler(PriorSampler):
    """Independent diagnostic Posterior stream using the same FP32 Gaussian draw."""
