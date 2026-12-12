"""Hénon-ROM 晶格基线。训练和评估时将数据 [p, q] 转为网络使用的 [q, p]。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Union

import numpy as np
import torch

from .common import atomic_torch_save, seed_everything, write_history
from .nn.henon_rom import GReflector, HenonLayer, HenonROM, Potential

PathLike = Union[str, Path]


@dataclass(frozen=True)
class HenonTrainingResult:
    model: HenonROM
    best_iteration: int
    best_validation_loss: float
    elapsed_seconds: float
    output_dir: Path


def _pq_to_qp(values: np.ndarray) -> np.ndarray:
    half = values.shape[-1] // 2
    return np.concatenate((values[..., half:], values[..., :half]), axis=-1)


def _qp_to_pq(values: np.ndarray) -> np.ndarray:
    return _pq_to_qp(values)


def _lattice_hamiltonian(states_qp: torch.Tensor, minimum_distance: float | None) -> torch.Tensor:
    half = states_qp.shape[-1] // 2
    q = states_qp[..., :half]
    p = states_qp[..., half:]
    distance = 1.0 + torch.roll(q, shifts=-1, dims=-1) - q
    if minimum_distance is not None:
        distance = distance.clamp_min(float(minimum_distance))
    ratio = 1.0 / distance
    kinetic = 0.5 * p.square()
    onsite = 1.0 - torch.cos(2.0 * torch.pi * q)
    pair = 0.05 * (ratio.pow(12) - 2.0 * ratio.pow(6))
    return (kinetic + onsite + pair).sum(dim=-1)


def _sample_windows(
    trajectories: np.ndarray,
    generator: np.random.Generator,
    batch_size: int,
    unroll_steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    if trajectories.shape[1] <= unroll_steps:
        raise ValueError("trajectory is shorter than unroll_steps + 1")
    count = min(
        int(batch_size),
        len(trajectories) * (trajectories.shape[1] - unroll_steps),
    )
    trajectory_indices = generator.integers(0, len(trajectories), size=count)
    starts = generator.integers(0, trajectories.shape[1] - unroll_steps, size=count)
    initial = trajectories[trajectory_indices, starts]
    targets = np.stack(
        [
            trajectories[trajectory_indices, starts + offset]
            for offset in range(1, unroll_steps + 1)
        ],
        axis=1,
    )
    return _pq_to_qp(initial), _pq_to_qp(targets)


def _loss(
    model: HenonROM,
    initial_qp: torch.Tensor,
    targets_qp: torch.Tensor,
    hamiltonian_weight: float,
    minimum_distance: float | None,
    *,
    create_graph: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    latent = model.encode(initial_qp, create_graph=create_graph)
    decoded = model.decode(latent, create_graph=create_graph)
    state_loss = torch.mean((decoded - initial_qp).square())
    initial_energy = _lattice_hamiltonian(initial_qp, None)

    def energy_error(values: torch.Tensor) -> torch.Tensor:
        difference = (
            _lattice_hamiltonian(values, minimum_distance) - initial_energy
        ) / initial_energy.detach().abs().clamp_min(1.0e-12)
        return torch.mean(difference.square())

    energy_loss = energy_error(decoded)
    for offset in range(targets_qp.shape[1]):
        latent = model.flow_step(latent, create_graph=create_graph)
        decoded = model.decode(latent, create_graph=create_graph)
        state_loss = state_loss + torch.mean((decoded - targets_qp[:, offset]).square())
        energy_loss = energy_loss + energy_error(decoded)
    return (
        state_loss + float(hamiltonian_weight) * energy_loss,
        state_loss,
        energy_loss,
    )


def _validation_loss(
    model: HenonROM,
    validation: np.ndarray,
    config: dict[str, Any],
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[float, float, float]:
    initial, targets = _sample_windows(
        validation,
        np.random.default_rng(0),
        min(256, len(validation) * max(1, validation.shape[1] - int(config["unroll_steps"]))),
        int(config["unroll_steps"]),
    )
    model.eval()
    losses = _loss(
        model,
        torch.as_tensor(initial, dtype=dtype, device=device),
        torch.as_tensor(targets, dtype=dtype, device=device),
        float(config["hamiltonian_weight"]),
        config.get("minimum_lattice_distance"),
        create_graph=False,
    )
    return tuple(float(value.detach().cpu()) for value in losses)  # type: ignore[return-value]


def train_henon_rom(
    train: np.ndarray,
    validation: np.ndarray,
    config: dict[str, Any],
    *,
    latent_dimension: int,
    seed: int,
    device: torch.device,
    output_dir: PathLike,
) -> HenonTrainingResult:
    """Fit the lattice Hénon-ROM and select one validation-best checkpoint."""
    seed_everything(seed)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    dtype = torch.float64 if str(config.get("dtype", "float64")) == "float64" else torch.float32
    model = HenonROM(
        train.shape[-1],
        latent_dimension,
        reducer_width=int(config["reducer_width"]),
        reducer_layers=int(config["reducer_layers"]),
        reflectors=int(config["reflectors"]),
        flow_width=int(config["flow_width"]),
        flow_layers=int(config["flow_layers"]),
    ).to(device=device, dtype=dtype)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["learning_rate"]))
    generator = np.random.default_rng(seed)
    history: list[dict[str, float | int]] = []
    best_loss = float("inf")
    best_iteration = -1
    stale = 0
    started = perf_counter()
    iterations = int(config["iterations"])
    interval = int(config["validation_interval"])
    checkpoint_path = destination / "model_best.pt"

    for iteration in range(1, iterations + 1):
        initial, targets = _sample_windows(
            train,
            generator,
            int(config["batch_size"]),
            int(config["unroll_steps"]),
        )
        noise_std = float(config.get("input_noise_std", 0.0))
        if noise_std:
            initial = initial + generator.normal(0.0, noise_std, size=initial.shape)
        warmup = int(config.get("hamiltonian_warmup_iterations", 0))
        ramp = int(config.get("hamiltonian_ramp_iterations", 0))
        target_weight = float(config["hamiltonian_weight"])
        if iteration <= warmup:
            weight = 0.0
        elif ramp:
            weight = target_weight * min(1.0, (iteration - warmup) / float(ramp))
        else:
            weight = target_weight

        model.train()
        optimizer.zero_grad(set_to_none=True)
        total, state_loss, energy_loss = _loss(
            model,
            torch.as_tensor(initial, dtype=dtype, device=device),
            torch.as_tensor(targets, dtype=dtype, device=device),
            weight,
            config.get("minimum_lattice_distance"),
            create_graph=True,
        )
        if not torch.isfinite(total):
            raise FloatingPointError(f"Hénon-ROM loss became non-finite at iteration {iteration}")
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        decay_steps = int(config.get("learning_rate_decay_steps", 0))
        if decay_steps and iteration % decay_steps == 0:
            for group in optimizer.param_groups:
                group["lr"] *= float(config.get("learning_rate_decay_rate", 1.0))
        if iteration % interval and iteration != iterations:
            continue

        validation_total, validation_state, validation_energy = _validation_loss(
            model, validation, config, device, dtype
        )
        history.append(
            {
                "iteration": iteration,
                "train_total": float(total.detach().cpu()),
                "train_state": float(state_loss.detach().cpu()),
                "train_hamiltonian": float(energy_loss.detach().cpu()),
                "hamiltonian_weight": weight,
                "validation_selection_loss": validation_total,
                "validation_state": validation_state,
                "validation_hamiltonian": validation_energy,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
            }
        )
        print(
            f"[Henon-ROM] iteration={iteration}/{iterations} "
            f"train={float(total.detach().cpu()):.6e} "
            f"validation={validation_total:.6e}",
            flush=True,
        )
        if validation_total < best_loss:
            best_loss = validation_total
            best_iteration = iteration
            stale = 0
            atomic_torch_save(
                {
                    "method": "Henon-ROM",
                    "model_state": model.state_dict(),
                    "model_config": config,
                    "full_dimension": train.shape[-1],
                    "latent_dimension": latent_dimension,
                    "seed": seed,
                    "best_iteration": best_iteration,
                    "validation_selection_loss": best_loss,
                },
                checkpoint_path,
            )
        else:
            stale += 1
            if stale >= int(config["patience"]):
                break

    if best_iteration < 0 or not checkpoint_path.is_file():
        raise RuntimeError("Hénon-ROM training finished without a valid checkpoint")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    write_history(history, destination / "history.csv")
    elapsed = perf_counter() - started
    return HenonTrainingResult(model, best_iteration, best_loss, elapsed, destination)


def evaluate_henon_rom(
    model: HenonROM,
    target_pq: np.ndarray,
    device: torch.device,
    *,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Return reconstruction and autonomous full-trajectory prediction."""
    model.eval()
    dtype = next(model.parameters()).dtype
    target_qp = _pq_to_qp(np.asarray(target_pq))
    reconstruction_chunks: list[np.ndarray] = []
    for start in range(0, len(target_qp), batch_size):
        batch = torch.as_tensor(target_qp[start : start + batch_size], dtype=dtype, device=device)
        reconstruction_chunks.append(
            model.reconstruct(batch, create_graph=False).detach().cpu().numpy()
        )
    reconstruction_qp = np.concatenate(reconstruction_chunks, axis=0)

    latent = model.encode(
        torch.as_tensor(target_qp[:1], dtype=dtype, device=device),
        create_graph=False,
    ).detach()
    prediction_qp = [model.decode(latent, create_graph=False).detach().cpu().numpy()[0]]
    for _ in range(1, len(target_qp)):
        latent = model.flow_step(latent, create_graph=False).detach()
        prediction_qp.append(model.decode(latent, create_graph=False).detach().cpu().numpy()[0])
    return _qp_to_pq(reconstruction_qp), _qp_to_pq(np.asarray(prediction_qp))


__all__ = [
    "GReflector",
    "HenonLayer",
    "HenonROM",
    "HenonTrainingResult",
    "Potential",
    "evaluate_henon_rom",
    "train_henon_rom",
]
