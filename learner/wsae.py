"""Complete Weakly Symplectic Autoencoder (WSAE) implementation.

This self-contained module defines the MLP autoencoder, decoder-Jacobian
symplectic penalty, weighted WSAE loss, validation-selected training loop,
checkpoint format, and loading function.  It depends only on NumPy, PyTorch,
and the Python standard library.  States use the canonical ordering
``x = [p, q]``.
"""

from __future__ import annotations

import csv
import json
import os
import random
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Union

import numpy as np
import torch
from torch import nn

PathLike = Union[str, Path]


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _atomic_torch_save(payload: object, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, destination)


def _atomic_json_dump(payload: dict[str, Any], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, destination)


def _write_history(rows: list[dict[str, Union[float, int]]], destination: Path) -> None:
    if not rows:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, destination)


def _flatten_trajectories(trajectories: np.ndarray) -> np.ndarray:
    values = np.asarray(trajectories)
    if values.ndim != 3:
        raise ValueError("expected shape [trajectories, frames, state_dimension]")
    if values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("trajectory arrays must not be empty")
    if not np.isfinite(values).all():
        raise ValueError("trajectories must contain only finite values")
    return values.reshape(-1, values.shape[-1])


def _activation(name: str) -> nn.Module:
    activations = {"tanh": nn.Tanh, "relu": nn.ReLU, "elu": nn.ELU, "sigmoid": nn.Sigmoid}
    try:
        return activations[name.lower()]()
    except KeyError as error:
        raise ValueError(f"unsupported activation: {name!r}") from error


def _make_mlp(widths: Iterable[int], activation: str) -> nn.Sequential:
    sizes = [int(value) for value in widths]
    if len(sizes) < 2 or any(value < 1 for value in sizes):
        raise ValueError("MLP widths must contain at least two positive dimensions")
    modules: list[nn.Module] = []
    for index, (in_features, out_features) in enumerate(zip(sizes[:-1], sizes[1:])):
        modules.append(nn.Linear(in_features, out_features))
        if index != len(sizes) - 2:
            modules.append(_activation(activation))
    return nn.Sequential(*modules)


def canonical_j_pq(
    dimension: int, *, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Return the canonical matrix for ``[p, q]`` coordinates."""
    if dimension % 2:
        raise ValueError("canonical dimensions must be even")
    half = dimension // 2
    matrix = torch.zeros((dimension, dimension), device=device, dtype=dtype)
    eye = torch.eye(half, device=device, dtype=dtype)
    matrix[:half, half:] = -eye
    matrix[half:, :half] = eye
    return matrix


class WeaklySymplecticAutoencoder(nn.Module):
    """MLP autoencoder regularized by the decoder pullback symplectic form."""

    def __init__(
        self,
        full_dimension: int,
        latent_dimension: int,
        hidden_layers: Iterable[int],
        activation: str,
    ) -> None:
        super().__init__()
        if full_dimension % 2 or latent_dimension % 2:
            raise ValueError("full_dimension and latent_dimension must be even")
        if not 0 < latent_dimension < full_dimension:
            raise ValueError("latent_dimension must be positive and smaller than full_dimension")
        self.full_dimension = int(full_dimension)
        self.latent_dimension = int(latent_dimension)
        self.hidden_layers = tuple(int(value) for value in hidden_layers)
        self.activation = activation
        self.encoder_network = _make_mlp(
            (self.full_dimension, *self.hidden_layers, self.latent_dimension), activation
        )
        self.decoder_network = _make_mlp(
            (self.latent_dimension, *reversed(self.hidden_layers), self.full_dimension), activation
        )
        self.register_buffer("shift", torch.zeros(self.full_dimension))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def encode(self, states: torch.Tensor) -> torch.Tensor:
        return self.encoder_network(states - self.shift)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return self.decoder_network(latent) + self.shift

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(states))


def decoder_jacobian(
    model: WeaklySymplecticAutoencoder, latent: torch.Tensor
) -> torch.Tensor:
    """Return ``d(decoder)/dz`` with shape ``[batch, full_dim, latent_dim]``."""
    columns: list[torch.Tensor] = []
    basis = torch.eye(model.latent_dimension, dtype=latent.dtype, device=latent.device)
    for vector in basis:
        direction = vector.expand_as(latent)
        _, derivative = torch.autograd.functional.jvp(
            model.decode, latent, direction, create_graph=True
        )
        columns.append(derivative)
    return torch.stack(columns, dim=-1)


def weak_symplectic_penalty(
    model: WeaklySymplecticAutoencoder, latent: torch.Tensor
) -> torch.Tensor:
    """Compute the decoder pullback error ``D^T J_full D - J_latent``."""
    jacobian = decoder_jacobian(model, latent)
    j_full = canonical_j_pq(model.full_dimension, device=latent.device, dtype=latent.dtype)
    j_latent = canonical_j_pq(model.latent_dimension, device=latent.device, dtype=latent.dtype)
    pullback = torch.einsum("bfi,fg,bgj->bij", jacobian, j_full, jacobian)
    return torch.mean(
        torch.sum((pullback - j_latent).square(), dim=(1, 2)) / model.latent_dimension**2
    )


def wsae_loss(
    model: WeaklySymplecticAutoencoder,
    states: torch.Tensor,
    data_weight: float,
    symplectic_batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return total, reconstruction, and weak-symplectic losses."""
    if not 0.0 <= data_weight <= 1.0:
        raise ValueError("data_weight must lie in [0, 1]")
    latent = model.encode(states)
    reconstruction_loss = torch.mean((model.decode(latent) - states).square())
    count = min(int(symplectic_batch_size), len(latent))
    if count < 1:
        raise ValueError("symplectic_batch_size must be positive")
    symplectic_loss = weak_symplectic_penalty(model, latent[:count])
    total = float(data_weight) * reconstruction_loss + (1.0 - float(data_weight)) * symplectic_loss
    return total, reconstruction_loss, symplectic_loss


@dataclass
class WSAETrainingResult:
    """Trained WSAE and validation-selected checkpoint information."""

    model: WeaklySymplecticAutoencoder
    best_iteration: int
    best_validation_loss: float
    history: list[dict[str, Union[float, int]]]
    output_dir: Path


def train_wsae(
    train_trajectories: np.ndarray,
    validation_trajectories: np.ndarray,
    model_config: dict[str, Any],
    *,
    latent_dimension: int,
    seed: int,
    device: Union[str, torch.device],
    output_dir: PathLike,
) -> WSAETrainingResult:
    """Train WSAE and select the best weighted validation loss."""
    _seed_everything(seed)
    resolved_device = torch.device(device)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    train_rows = _flatten_trajectories(train_trajectories)
    validation_rows = _flatten_trajectories(validation_trajectories)
    if train_rows.shape[1] != validation_rows.shape[1]:
        raise ValueError("training and validation state dimensions must match")

    model = WeaklySymplecticAutoencoder(
        full_dimension=train_rows.shape[1],
        latent_dimension=int(latent_dimension),
        hidden_layers=model_config["hidden_layers"],
        activation=str(model_config["activation"]),
    ).to(device=resolved_device, dtype=torch.float32)
    with torch.no_grad():
        model.shift.copy_(
            torch.as_tensor(train_rows.mean(axis=0), dtype=torch.float32, device=resolved_device)
        )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(model_config["learning_rate"]),
        weight_decay=float(model_config.get("weight_decay", 1e-6)),
    )
    iterations = _positive_int(model_config, "iterations")
    batch_size = _positive_int(model_config, "batch_size")
    validation_interval = _positive_int(model_config, "validation_interval")
    patience = _positive_int(model_config, "patience")
    symplectic_batch_size = _positive_int(model_config, "symplectic_batch_size")
    data_weight = float(model_config["alpha"])
    if not 0.0 <= data_weight <= 1.0:
        raise ValueError("alpha must lie in [0, 1]")
    checkpoint_config = {**model_config, "latent_dimension": int(latent_dimension)}
    rng = np.random.default_rng(seed)
    best_loss = float("inf")
    best_iteration = -1
    no_improvement = 0
    history: list[dict[str, Union[float, int]]] = []
    started = perf_counter()

    for iteration in range(1, iterations + 1):
        indices = rng.integers(0, len(train_rows), size=min(batch_size, len(train_rows)))
        batch = torch.as_tensor(train_rows[indices], dtype=torch.float32, device=resolved_device)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss, reconstruction_loss, symplectic_loss = wsae_loss(
            model, batch, data_weight, symplectic_batch_size
        )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"WSAE produced a non-finite loss at iteration {iteration}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if iteration % validation_interval != 0 and iteration != iterations:
            continue
        validation_loss = _validation_loss(
            model,
            validation_rows,
            resolved_device,
            data_weight,
            symplectic_batch_size,
            max(batch_size, 1024),
        )
        history.append(
            {
                "iteration": iteration,
                "train_total": float(loss.detach().cpu()),
                "train_reconstruction": float(reconstruction_loss.detach().cpu()),
                "train_symplectic": float(symplectic_loss.detach().cpu()),
                "validation_selection_loss": validation_loss,
            }
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_iteration = iteration
            no_improvement = 0
            _atomic_torch_save(
                {
                    "model_state": model.state_dict(),
                    "model_config": checkpoint_config,
                    "full_dimension": int(train_rows.shape[1]),
                    "method": "WSAE",
                    "method_name": "Weakly Symplectic Autoencoder",
                    "seed": seed,
                    "iteration": iteration,
                    "validation_selection_loss": best_loss,
                },
                destination / "model_best.pt",
            )
        else:
            no_improvement += 1
            if no_improvement >= patience:
                break

    checkpoint_path = destination / "model_best.pt"
    if best_iteration < 0 or not checkpoint_path.is_file():
        raise RuntimeError("WSAE training finished without a valid checkpoint")
    checkpoint = torch.load(checkpoint_path, map_location=resolved_device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    _write_history(history, destination / "history.csv")
    _atomic_json_dump(
        {
            "method": "WSAE",
            "method_name": "Weakly Symplectic Autoencoder",
            "seed": seed,
            "loss": "alpha * reconstruction_mse + (1-alpha) * symplectic_penalty",
            "selection_split": "validation_only",
            "blind_target_used": False,
            "best_iteration": best_iteration,
            "best_validation_selection_loss": best_loss,
            "elapsed_seconds": perf_counter() - started,
            "model_config": checkpoint_config,
        },
        destination / "training_metadata.json",
    )
    return WSAETrainingResult(model, best_iteration, best_loss, history, destination)


def load_wsae(
    checkpoint_path: PathLike,
    *,
    device: Union[str, torch.device] = "cpu",
) -> tuple[WeaklySymplecticAutoencoder, dict[str, Any]]:
    """Rebuild WSAE from a checkpoint written by ``train_wsae``."""
    path = Path(checkpoint_path)
    resolved_device = torch.device(device)
    checkpoint = torch.load(path, map_location=resolved_device, weights_only=False)
    if checkpoint.get("method") != "WSAE":
        raise ValueError("checkpoint is not a WSAE checkpoint")
    config = dict(checkpoint["model_config"])
    full_dimension = int(checkpoint.get("full_dimension", _infer_full_dimension(checkpoint)))
    latent_dimension = int(config.get("latent_dimension", _infer_latent_dimension(checkpoint)))
    model = WeaklySymplecticAutoencoder(
        full_dimension=full_dimension,
        latent_dimension=latent_dimension,
        hidden_layers=config["hidden_layers"],
        activation=str(config["activation"]),
    ).to(device=resolved_device, dtype=torch.float32)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def _reconstruction_mse(
    model: nn.Module, rows: np.ndarray, device: torch.device, batch_size: int
) -> float:
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            batch = torch.as_tensor(
                rows[start : start + batch_size], dtype=torch.float32, device=device
            )
            residual = model(batch) - batch
            total += float(residual.square().sum().cpu())
            count += residual.numel()
    return total / max(count, 1)


def _validation_loss(
    model: WeaklySymplecticAutoencoder,
    rows: np.ndarray,
    device: torch.device,
    data_weight: float,
    symplectic_batch_size: int,
    batch_size: int,
) -> float:
    reconstruction = _reconstruction_mse(model, rows, device, batch_size)
    count = min(len(rows), symplectic_batch_size)
    batch = torch.as_tensor(rows[:count], dtype=torch.float32, device=device)
    model.eval()
    symplectic = weak_symplectic_penalty(model, model.encode(batch))
    return data_weight * reconstruction + (1.0 - data_weight) * float(symplectic.detach().cpu())


def _positive_int(config: dict[str, Any], name: str) -> int:
    value = int(config[name])
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return value


def _infer_full_dimension(checkpoint: dict[str, Any]) -> int:
    for name, value in checkpoint["model_state"].items():
        if name.endswith("encoder_network.0.weight") and value.ndim == 2:
            return int(value.shape[1])
    raise ValueError("checkpoint does not contain an inferable full state dimension")


def _infer_latent_dimension(checkpoint: dict[str, Any]) -> int:
    candidates: list[tuple[int, int]] = []
    for name, value in checkpoint["model_state"].items():
        if name.startswith("encoder_network.") and name.endswith(".weight") and value.ndim == 2:
            index = int(name.removeprefix("encoder_network.").removesuffix(".weight"))
            candidates.append((index, int(value.shape[0])))
    if not candidates:
        raise ValueError("checkpoint does not contain an inferable latent dimension")
    return max(candidates)[1]


__all__ = [
    "WSAETrainingResult",
    "WeaklySymplecticAutoencoder",
    "canonical_j_pq",
    "decoder_jacobian",
    "load_wsae",
    "train_wsae",
    "weak_symplectic_penalty",
    "wsae_loss",
]
