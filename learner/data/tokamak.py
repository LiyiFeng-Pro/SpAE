"""托卡马克中带电粒子的初值采样、哈密顿方程和隐式中点积分。"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Optional, Tuple, Union

import numpy as np
import torch

from ..common import resolve_device, torch_dtype
from .base import TrajectoryData, _base_metadata, _HistoryWriter, _split_counts


def _generate_tokamak(
    config: dict[str, Any], output_dir: Optional[Union[str, Path]]
) -> TrajectoryData:
    spec = config["data"]
    n = int(spec["particles"])
    frames = int(spec["frames"])
    split_counts = _split_counts(spec)
    total = sum(split_counts)
    base_rng = random.Random(int(config["seed"]))
    perturb_rng = random.Random(int(spec["perturb_seed"]))

    q_base = np.zeros((n, 3), dtype=np.float64)
    p_base = np.empty((n, 3), dtype=np.float64)
    for particle in range(n):
        q_base[particle, 0] = base_rng.uniform(*spec["position_x_range"])
        p_base[particle] = [base_rng.uniform(*spec["momentum_range"]) for _ in range(3)]
    epsilon = float(spec["epsilon"])
    q = np.empty((total, n, 3), dtype=np.float64)
    p = np.empty((total, n, 3), dtype=np.float64)
    q[0], p[0] = q_base, np.round(p_base, 8)
    for trajectory in range(1, total):
        for particle in range(n):
            q[trajectory, particle] = q_base[particle] + [
                perturb_rng.uniform(-epsilon, epsilon) for _ in range(3)
            ]
            p[trajectory, particle] = np.round(
                p_base[particle] + [perturb_rng.uniform(-epsilon, epsilon) for _ in range(3)],
                8,
            )

    state = _tokamak_pack(p, q)
    writer = _HistoryWriter(split_counts, frames, 6 * n, output_dir, np.float64)
    writer.write(0, state)
    device = resolve_device(config.get("device"))
    dtype = torch_dtype(config)
    state_t = torch.as_tensor(state, device=device, dtype=dtype)
    with torch.no_grad():
        for step in range(1, frames):
            state_t = tokamak_implicit_midpoint_step(state_t, spec)
            writer.write(step, state_t.detach().cpu().numpy())
    train, validation, target = writer.finish()
    metadata = _base_metadata(
        config,
        stored_frames=frames,
        integration_advances=frames - 1,
        state_order="p_particle_xyz_then_q_particle_xyz",
    )
    metadata["generation_device"] = str(device)
    metadata["data_mode"] = "legacy_perturb"
    metadata["perturb_seed"] = int(spec["perturb_seed"])
    return TrajectoryData(train=train, validation=validation, target=target[0], metadata=metadata)


def _tokamak_pack(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """按粒子顺序展平三维向量后将动量和位置拼接成完整状态。"""
    return np.concatenate((p.reshape(*p.shape[:-2], -1), q.reshape(*q.shape[:-2], -1)), axis=-1)


def _tokamak_unpack(state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    half_dimension = state.shape[-1] // 2
    n = half_dimension // 3
    p = state[..., :half_dimension].reshape(*state.shape[:-1], n, 3)
    q = state[..., half_dimension:].reshape(*state.shape[:-1], n, 3)
    return p, q


def tokamak_rhs(state: torch.Tensor, spec: dict[str, Any]) -> torch.Tensor:
    """计算托卡马克哈密顿方程右端的动量和位置导数。"""
    p, q = _tokamak_unpack(state)
    x, y, z = q.unbind(dim=-1)
    radius_squared = x.square() + y.square()
    radius = torch.sqrt(radius_squared)
    radial_offset_squared = (radius - float(spec["R_m"])).square() + z.square()
    b = radial_offset_squared / (4.0 * radius_squared)

    radius_x = x / radius
    radius_y = y / radius
    b_x = (2.0 * (radius - float(spec["R_m"])) * radius_x) / (
        4.0 * radius_squared
    ) - radial_offset_squared * x / (2.0 * radius_squared.square())
    b_y = (2.0 * (radius - float(spec["R_m"])) * radius_y) / (
        4.0 * radius_squared
    ) - radial_offset_squared * y / (2.0 * radius_squared.square())
    b_z = z / (2.0 * radius_squared)

    vector_potential = torch.stack(
        (
            0.5 * x * z / radius_squared - y * b,
            0.5 * y * z / radius_squared + x * b,
            -0.25 * torch.log(radius_squared),
        ),
        dim=-1,
    )
    velocity = p - vector_potential

    jacobian_rows = torch.stack(
        (
            torch.stack(
                (
                    0.5 * z * (y.square() - x.square()) / radius_squared.square() - y * b_x,
                    -x * y * z / radius_squared.square() - b - y * b_y,
                    0.5 * x / radius_squared - y * b_z,
                ),
                dim=-1,
            ),
            torch.stack(
                (
                    -x * y * z / radius_squared.square() + b + x * b_x,
                    0.5 * z * (x.square() - y.square()) / radius_squared.square() + x * b_y,
                    0.5 * y / radius_squared + x * b_z,
                ),
                dim=-1,
            ),
            torch.stack(
                (-x / (2.0 * radius_squared), -y / (2.0 * radius_squared), torch.zeros_like(x)),
                dim=-1,
            ),
        ),
        dim=-2,
    )
    coupling = torch.matmul(jacobian_rows.transpose(-1, -2), velocity.unsqueeze(-1)).squeeze(-1)

    x_phi = x - float(spec["R_phi"])
    rho_squared = x_phi.square() + y.square() + z.square()
    common = float(spec["k2"]) + float(spec["k4"]) * rho_squared
    gradient_phi = torch.stack(
        (
            common * x_phi + float(spec["kc"]) * y * z,
            common * y + float(spec["kc"]) * x_phi * z,
            common * z + float(spec["kc"]) * x_phi * y,
        ),
        dim=-1,
    )
    dp = coupling - gradient_phi
    return _tokamak_pack_torch(dp, velocity)


def _tokamak_pack_torch(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return torch.cat((p.reshape(*p.shape[:-2], -1), q.reshape(*q.shape[:-2], -1)), dim=-1)


def tokamak_implicit_midpoint_step(state: torch.Tensor, spec: dict[str, Any]) -> torch.Tensor:
    """通过不动点迭代求解隐式中点方程。用相邻迭代值之差判断收敛。"""
    dt = float(spec["dt"])
    next_state = state + dt * tokamak_rhs(state, spec)
    tolerance = float(spec.get("midpoint_tolerance", 1e-11))
    for _ in range(int(spec.get("midpoint_iterations", 10))):
        candidate = state + dt * tokamak_rhs(0.5 * (state + next_state), spec)
        residual = torch.max(torch.abs(candidate - next_state)).item()
        next_state = candidate
        if residual <= tolerance:
            break
    if not torch.isfinite(next_state).all():
        raise FloatingPointError("Tokamak implicit midpoint step produced a non-finite state")
    return next_state
