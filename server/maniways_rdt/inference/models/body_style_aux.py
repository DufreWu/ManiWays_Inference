"""Independent Style optimization routes; see training spec, round1 contract."""

from contextlib import contextmanager
import copy
import math

import numpy as np
import torch
from torch import nn


def prefix_distance_setting(aux):
    """Select an explicit unit; legacy configurations keep the metre default."""
    if "min_distance_rad" in aux:
        if "min_distance_m" in aux or aux.get("mode") != "conflict":
            raise ValueError("Joint-radian prefix distance requires conflict and excludes metre thresholds")
        key = "min_distance_rad"
    else:
        key = "min_distance_m"
    value = aux.get(key, .05)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError("Auxiliary distance threshold must be finite and positive")
    return key, value


def optimization_settings(style):
    """Absent/disabled options keep the original A path, tensors and random stream."""
    injection = style.get("injection", "cross_attention")
    if injection not in ("cross_attention", "main_seq"):
        raise ValueError("STYLE_INJECTION must be cross_attention or main_seq")
    aux = style.get("auxiliary", {})
    mode, weight = aux.get("mode", "none"), aux.get("weight", 0.)
    if (mode not in ("none", "generation", "conflict") or isinstance(weight, bool)
            or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight < 0):
        raise ValueError("Style auxiliary mode/weight must be explicit and finite/nonnegative")
    active = mode != "none" and weight > 0
    if (injection == "main_seq" and active or (injection == "main_seq" or active)
            and (style["loss"].get("kl_mode", "conditional") != "conditional"
                 or style["loss"].get("action_focus_weight", 1.) != 1.)):
        raise ValueError("Round1 routes are independent A extensions; do not combine routes, V3 or V4")
    if not active:
        return injection, None
    distance_key, distance = prefix_distance_setting(aux)
    values = dict(mode=mode, weight=float(weight), pairs=aux.get("pairs", 1 if mode == "generation" else 3),
                  seed=aux.get("seed", style["seed"]+3), **{distance_key: distance},
                  timestep_min=aux.get("timestep_min", 700), timestep_max=aux.get("timestep_max", 850),
                  checkpointing=aux.get("checkpointing", True))
    if (type(values["pairs"]) is not int or values["pairs"] <= 0
            or type(values["seed"]) is not int or values["seed"] < 0
            or type(values["checkpointing"]) is not bool
            or any(type(values[k]) is not int for k in ("timestep_min", "timestep_max"))
            or not 0 <= values["timestep_min"] <= values["timestep_max"]):
        raise ValueError("Invalid auxiliary pair count, seed, distance, checkpointing or timestep range")
    return injection, values


class AuxiliaryRandomState:
    """Fresh independent CPU/CUDA/NumPy streams, explicitly checkpointed per rank.

    This isolates added auxiliary draws from the original BC/BodyDiff streams.
    It never keys noise or dropout to a demonstration or optimizer update.
    """

    def __init__(self, seed, rank, device):
        self.device = torch.device(device)
        self.seed, self.rank = int(seed), int(rank)
        self.numpy = np.random.default_rng(np.random.SeedSequence([seed, rank]))
        draw_seed = int(self.numpy.integers(0, 2**63))
        self.cpu = torch.Generator().manual_seed(draw_seed).get_state()
        self.cuda = (torch.Generator(device=self.device).manual_seed(draw_seed).get_state()
                     if self.device.type == "cuda" else None)
        self.draws = 0

    @contextmanager
    def use(self):
        devices = [self.device.index if self.device.index is not None else torch.cuda.current_device()] \
            if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.set_rng_state(self.cpu)
            if self.cuda is not None:
                torch.cuda.set_rng_state(self.cuda, self.device)
            try:
                yield
            finally:
                self.cpu = torch.get_rng_state()
                if self.cuda is not None:
                    self.cuda = torch.cuda.get_rng_state(self.device)

    def state_dict(self):
        return dict(version=1, seed=self.seed, rank=self.rank, device_type=self.device.type,
                    numpy=copy.deepcopy(self.numpy.bit_generator.state), cpu=self.cpu.clone(),
                    cuda=self.cuda.clone() if self.cuda is not None else None, draws=self.draws)

    def load_state_dict(self, state):
        if (state["version"] != 1 or state["seed"] != self.seed or state["rank"] != self.rank
                or state["device_type"] != self.device.type):
            raise ValueError("Auxiliary RNG identity differs from this rank/configuration")
        self.numpy.bit_generator.state = state["numpy"]
        self.cpu, self.cuda, self.draws = state["cpu"].cpu(), state["cuda"], state["draws"]
        if self.cuda is not None:
            self.cuda = self.cuda.cpu()


class DifferentiableBodyGeometry(nn.Module):
    """Recorded URDF revolute chain -> original dimensionless shoulder-wrist21D.

    Fixed matrices are serialized in the model configuration, require no SDK at
    training/inference time, and are not trainable or extra checkpoint tensors.
    """

    def __init__(self, specification):
        super().__init__()
        if (specification.get("version") != 1 or specification["joint_names"] != [f"panda_joint{i}" for i in range(1, 8)]
                or specification["nodes"] != [f"panda_link{i}" for i in range(1, 8)]):
            raise ValueError("Unverified differentiable Panda FK specification")
        for name, shape in (("translations", (7, 3)), ("rotations", (7, 3, 3)),
                            ("axes", (7, 3)), ("base_rotation", (3, 3))):
            value = torch.tensor(specification[name], dtype=torch.float32)
            if value.shape != shape or not torch.isfinite(value).all():
                raise ValueError("Invalid fixed FK matrices")
            self.register_buffer(name, value, persistent=False)

    def nodes(self, joints):
        if joints.shape[-1] != 7 or not torch.isfinite(joints).all():
            raise ValueError("FK requires finite physical seven-joint angles")
        with torch.autocast(device_type=joints.device.type, enabled=False):
            q = joints.float()
            rotation = self.base_rotation.expand(*q.shape[:-1], 3, 3)
            position = torch.zeros((*q.shape[:-1], 3), device=q.device, dtype=torch.float32)
            eye = torch.eye(3, device=q.device)
            points = []
            for i in range(7):
                position = position + (rotation @ self.translations[i, :, None]).squeeze(-1)
                axis = self.axes[i]
                x, y, z = axis.unbind()
                zero = x.new_zeros(())
                skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero)).reshape(3, 3)
                angle = q[..., i, None, None]
                turn = eye + angle.sin()*skew + (1-angle.cos())*(skew @ skew)
                rotation = rotation @ self.rotations[i] @ turn
                points.append(position)
            return torch.stack(points, dim=-2)

    def forward(self, joints):
        with torch.autocast(device_type=joints.device.type, enabled=False):
            points = self.nodes(joints)
            shoulder = points[..., 1, :]
            axis = points[..., 6, :] - shoulder
            length = torch.linalg.vector_norm(axis, dim=-1, keepdim=True)
            if (length < 1e-8).any():
                raise ValueError("Degenerate generated shoulder-wrist axis")
            axis = axis / length
            up = torch.zeros_like(axis)
            up[..., 2] = 1
            up = up - axis*axis[..., 2:3]
            norm = torch.linalg.vector_norm(up, dim=-1, keepdim=True)
            if (norm < 1e-8).any():
                raise ValueError("Vertical generated shoulder-wrist singularity")
            up = up / norm
            basis = torch.stack((up, torch.linalg.cross(axis, up, dim=-1), axis), dim=-1)
            return ((points - shoulder[..., None, :]) @ basis).flatten(-2) / .5


def physical_arm_targets(actions, minimum, maximum, indices):
    """Original fixed action inverse normalization; no clipping or gripper/FK."""
    with torch.autocast(device_type=actions.device.type, enabled=False):
        lower = actions.new_tensor(minimum, dtype=torch.float32)
        span = actions.new_tensor(maximum, dtype=torch.float32) - lower
        return (actions[..., indices].float()+1)*span/2 + lower
