"""Unified trajectory generation for the lattice, Tokamak, and two-stream systems."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Tuple, Union

import numpy as np
import torch

from .common import atomic_json_dump, resolve_device, torch_dtype


@dataclass
class TrajectoryData:
    """Disjoint trajectory splits in canonical state ordering (momentum, position)."""

    train: np.ndarray
    validation: np.ndarray
    target: np.ndarray
    metadata: dict[str, Any]

    @property
    def frames(self) -> int:
        return int(self.target.shape[0])

    @property
    def state_dimension(self) -> int:
        return int(self.target.shape[1])

    def assert_no_leakage(self) -> None:
        """Validate the split layout before any learner receives the data.

        The target has deliberately different rank from the train/validation
        tensors, but all three objects must share the same frame and state
        dimensions and must not share backing storage. This catches accidental
        slicing or concatenation mistakes at the public data boundary.
        """
        if self.train.ndim != 3 or self.validation.ndim != 3 or self.target.ndim != 2:
            raise ValueError(
                "expected train/validation=[trajectories, frames, state] and target=[frames, state]"
            )
        if (
            self.train.shape[1:] != self.target.shape
            or self.validation.shape[1:] != self.target.shape
        ):
            raise ValueError("all splits must have identical [frames, state] dimensions")
        if self.train.shape[0] < 1 or self.validation.shape[0] < 1:
            raise ValueError(
                "train and validation splits must both contain at least one trajectory"
            )
        if (
            np.shares_memory(self.train, self.validation)
            or np.shares_memory(self.train, self.target)
            or np.shares_memory(self.validation, self.target)
        ):
            raise ValueError("train, validation, and blind target arrays must use disjoint storage")

    def save_manifest(self, destination: Union[str, Path]) -> None:
        """Write the split shapes and no-leakage contract."""
        payload = dict(self.metadata)
        payload["shapes"] = {
            "train": list(self.train.shape),
            "validation": list(self.validation.shape),
            "target": list(self.target.shape),
        }
        payload["no_leakage"] = {
            "blind_target_used_for_reducer_fit": False,
            "blind_target_used_for_normalizer_fit": False,
            "blind_target_used_for_hnn_training": False,
            "blind_target_used_for_checkpoint_selection": False,
        }
        atomic_json_dump(payload, Path(destination) / "data_manifest.json")


class _HistoryWriter:
    """Store trajectory snapshots either in memory or directly into .npy memmaps."""

    def __init__(
        self,
        split_counts: tuple[int, int, int],
        frames: int,
        state_dimension: int,
        output_dir: Optional[Union[str, Path]],
        dtype: np.dtype,
    ) -> None:
        self.train_count, self.validation_count, self.target_count = split_counts
        shapes = (
            (self.train_count, frames, state_dimension),
            (self.validation_count, frames, state_dimension),
            (self.target_count, frames, state_dimension),
        )
        if output_dir is None:
            self.train, self.validation, self.target = (
                np.empty(shape, dtype=dtype) for shape in shapes
            )
        else:
            destination = Path(output_dir)
            destination.mkdir(parents=True, exist_ok=True)
            self.train = np.lib.format.open_memmap(
                destination / "train.npy", mode="w+", dtype=dtype, shape=shapes[0]
            )
            self.validation = np.lib.format.open_memmap(
                destination / "validation.npy", mode="w+", dtype=dtype, shape=shapes[1]
            )
            self.target = np.lib.format.open_memmap(
                destination / "target.npy", mode="w+", dtype=dtype, shape=shapes[2]
            )

    def write(self, snapshot: int, state: np.ndarray) -> None:
        first = self.train_count
        second = first + self.validation_count
        self.train[:, snapshot] = state[:first]
        self.validation[:, snapshot] = state[first:second]
        self.target[:, snapshot] = state[second:]

    def finish(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        for array in (self.train, self.validation, self.target):
            if isinstance(array, np.memmap):
                array.flush()
        return self.train, self.validation, self.target


def generate_dataset(
    config: dict[str, Any], output_dir: Optional[Union[str, Path]] = None
) -> TrajectoryData:
    """Generate one complete, disjoint benchmark dataset from a validated config.

    The output stores the initial snapshot.  For two-stream, `advances=1000`
    therefore means exactly 1001 stored frames with indices 0 through 1000.
    """
    system = config["system"]
    if system == "lattice":
        data = _generate_lattice(config, output_dir)
    elif system == "tokamak":
        data = _generate_tokamak(config, output_dir)
    elif system == "two_stream":
        data = _generate_two_stream(config, output_dir)
    else:  # pragma: no cover - guarded by config validation
        raise ValueError(f"Unknown system {system!r}")
    data.assert_no_leakage()
    if output_dir is not None:
        data.save_manifest(output_dir)
    return data


def _split_counts(data: dict[str, Any]) -> Tuple[int, int, int]:
    return (
        int(data["train_trajectories"]),
        int(data["validation_trajectories"]),
        int(data["target_trajectories"]),
    )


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
    """Advance all lattice trajectories by one velocity-Verlet step."""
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
        # Preserve the historical draw order: x noise, then velocity noise,
        # with the first trajectory left unperturbed.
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
    """Sample the modulated-position and two-stream velocity distributions."""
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
    """Advance all two-stream trajectories by one velocity-Verlet step."""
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
    """Pack particle-major ``(x, y, z)`` vectors as ``[p.ravel(), q.ravel()]``."""
    return np.concatenate((p.reshape(*p.shape[:-2], -1), q.reshape(*q.shape[:-2], -1)), axis=-1)


def _tokamak_unpack(state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    half_dimension = state.shape[-1] // 2
    n = half_dimension // 3
    p = state[..., :half_dimension].reshape(*state.shape[:-1], n, 3)
    q = state[..., half_dimension:].reshape(*state.shape[:-1], n, 3)
    return p, q


def tokamak_rhs(state: torch.Tensor, spec: dict[str, Any]) -> torch.Tensor:
    """Canonical vector field for the potential Tokamak Hamiltonian."""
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
    """Fixed-point solve of one implicit-midpoint step with a residual check."""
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


def _base_metadata(
    config: dict[str, Any], stored_frames: int, integration_advances: int, state_order: str
) -> dict[str, Any]:
    data = config["data"]
    return {
        "system": config["system"],
        "experiment_name": config["name"],
        "seed": int(config["seed"]),
        "state_order": state_order,
        "stored_frames": int(stored_frames),
        "integration_advances": int(integration_advances),
        "time_step": float(data["dt"]),
        "train_trajectories": int(data["train_trajectories"]),
        "validation_trajectories": int(data["validation_trajectories"]),
        "blind_target_trajectories": int(data["target_trajectories"]),
        "epsilon": float(data["epsilon"]),
    }
