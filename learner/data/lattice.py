"""一维晶格的初值采样和速度 Verlet 积分。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Union

import numpy as np

from .base import TrajectoryData, _base_metadata, _HistoryWriter, _split_counts


def _generate_lattice(
    config: dict[str, Any], output_dir: Optional[Union[str, Path]]
) -> TrajectoryData:
    spec = config["data"]
    n = int(spec["particles"])
    frames = int(spec["frames"])
    split_counts = _split_counts(spec)
    total = sum(split_counts)
    rng = np.random.RandomState(int(config["seed"]))
    p_base = float(spec["base_momentum_range"]) * (2.0 * rng.rand(n) - 1.0)
    q_base = float(spec["base_displacement_range"]) * (2.0 * rng.rand(n) - 1.0)
    epsilon = float(spec["epsilon"])
    p = p_base[None, :] + rng.normal(0.0, epsilon, size=(total, n))
    q = q_base[None, :] + rng.normal(0.0, epsilon, size=(total, n))

    writer = _HistoryWriter(split_counts, frames, 2 * n, output_dir, np.float64)
    writer.write(0, np.concatenate((p, q), axis=1))
    for step in range(1, frames):
        p, q = lattice_velocity_verlet_step(p, q, spec)
        writer.write(step, np.concatenate((p, q), axis=1))
    train, validation, target = writer.finish()
    metadata = _base_metadata(
        config, stored_frames=frames, integration_advances=frames - 1, state_order="p_then_q"
    )
    return TrajectoryData(train=train, validation=validation, target=target[0], metadata=metadata)


def lattice_velocity_verlet_step(
    p: np.ndarray, q: np.ndarray, spec: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """用速度 Verlet 方法将全部晶格轨迹推进一步。"""
    dt = float(spec["dt"])
    mass = float(spec["mass"])

    def force(displacement: np.ndarray) -> np.ndarray:
        r = 1.0 + np.roll(displacement, -1, axis=1) - displacement
        pair = float(spec["pair_strength"])
        sigma = float(spec["sigma"])
        derivative_v = pair * (-12.0 * sigma**12 / r**13 + 12.0 * sigma**6 / r**7)
        derivative_u = (
            2.0 * np.pi * float(spec["onsite_strength"]) * np.sin(2.0 * np.pi * displacement)
        )
        return -(derivative_u - derivative_v + np.roll(derivative_v, 1, axis=1))

    p_half = p + 0.5 * dt * force(q)
    q_next = q + dt * p_half / mass
    p_next = p_half + 0.5 * dt * force(q_next)
    return p_next, q_next
