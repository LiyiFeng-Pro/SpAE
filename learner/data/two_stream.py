"""一维双流不稳定性实验的初值采样和速度 Verlet 积分。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Tuple, Union

import numpy as np

from .base import TrajectoryData, _base_metadata, _HistoryWriter, _split_counts


def _generate_two_stream(
    config: dict[str, Any], output_dir: Optional[Union[str, Path]]
) -> TrajectoryData:
    spec = config["data"]
    n = int(spec["particles"])
    frames = int(spec["frames"])
    advances = int(spec["advances"])
    split_counts = _split_counts(spec)
    total = sum(split_counts)
    if frames != advances + 1:
        raise ValueError("two-stream requires frames == advances + 1")

    x_base, velocity_base, length = two_stream_base_initial_condition(spec)
    perturb_rng = np.random.RandomState(int(spec["perturb_seed"]))
    epsilon = float(spec["epsilon"])
    x = np.empty((total, n), dtype=np.float64)
    velocity = np.empty((total, n), dtype=np.float64)
    x[0], velocity[0] = x_base, velocity_base
    for trajectory in range(1, total):
        # 沿用原实验的采样顺序。第一条轨迹不加扰动。其余轨迹先扰动位置再扰动速度。
        x[trajectory] = x_base + perturb_rng.normal(0.0, epsilon, size=n)
        velocity[trajectory] = velocity_base + perturb_rng.normal(0.0, epsilon, size=n)
    p = float(spec["mass"]) * velocity

    writer = _HistoryWriter(split_counts, frames, 2 * n, output_dir, np.float64)
    writer.write(0, np.concatenate((p, x), axis=1))
    for step in range(1, frames):
        p, x = two_stream_velocity_verlet_step(p, x, spec, length)
        writer.write(step, np.concatenate((p, x), axis=1))
    train, validation, target = writer.finish()
    metadata = _base_metadata(
        config, stored_frames=frames, integration_advances=advances, state_order="p_then_q"
    )
    metadata["domain_length"] = length
    return TrajectoryData(train=train, validation=validation, target=target[0], metadata=metadata)


def two_stream_base_initial_condition(spec: dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, float]:
    """按调制后的位置分布和双流速度分布采样。"""
    n = int(spec["particles"])
    rng = np.random.default_rng(int(spec["base_seed"]))
    h_parameter = float(spec["h_parameter"])
    length = 2.0 * np.pi / h_parameter
    alpha = float(spec["modulation_amplitude"])
    wave = float(spec["modulation_wavenumber"])

    positions: list[float] = []
    maximum_weight = 1.0 + abs(alpha)
    while len(positions) < n:
        proposal = rng.uniform(0.0, length, n)
        weight = 1.0 + alpha * np.cos(wave * proposal)
        positions.extend(proposal[rng.random(n) < weight / maximum_weight])
    x_base = np.asarray(positions[:n])
    x_base += (rng.random(n) - 0.5) * (length / (10 * n))

    velocities: list[float] = []
    while len(velocities) < n:
        proposal = rng.uniform(-5.0, 5.0, n)
        ordinate = rng.uniform(0.0, 1.0, n)
        density = proposal**2 * np.exp(-0.5 * proposal**2) / np.sqrt(2.0 * np.pi)
        velocities.extend(proposal[ordinate < density / density.max()])
    return x_base, np.asarray(velocities[:n]), length


def two_stream_velocity_verlet_step(
    p: np.ndarray,
    q: np.ndarray,
    spec: dict[str, Any],
    length: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """用速度 Verlet 方法将全部双流轨迹推进一步。"""
    dt = float(spec["dt"])
    mass = float(spec["mass"])

    def acceleration(position: np.ndarray) -> np.ndarray:
        modes = np.arange(1, int(spec["ewald_modes"]) + 1, dtype=np.float64)
        wave_numbers = 2.0 * np.pi * modes / length
        alpha_ewald = (
            7.0 / length if spec["ewald_alpha"] == "7_over_L" else float(spec["ewald_alpha"])
        )
        weights = wave_numbers * np.exp(-(wave_numbers**2) / (4.0 * alpha_ewald**2))
        phase = position[:, None, :] * wave_numbers[None, :, None]
        sine = np.sin(phase)
        cosine = np.cos(phase)
        sine_sum = sine.sum(axis=2)
        cosine_sum = cosine.sum(axis=2)
        contribution = weights[None, :, None] * (
            sine * cosine_sum[:, :, None] - cosine * sine_sum[:, :, None]
        )
        coefficient = float(spec["charge"]) ** 2 / (2.0 * np.pi * float(spec["epsilon0"]) * mass)
        result = coefficient * contribution.sum(axis=1)
        return result - result.mean(axis=1, keepdims=True)

    p_half = p + 0.5 * dt * mass * acceleration(q)
    q_next = q + dt * p_half / mass
    p_next = p_half + 0.5 * dt * mass * acceleration(q_next)
    return p_next, q_next
