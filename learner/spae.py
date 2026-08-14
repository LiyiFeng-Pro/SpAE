"""Complete Symplecticity-Preserving Autoencoder (SpAE) implementation.

The file is intentionally self-contained: it defines the architecture,
reconstruction loss, validation-selected training loop, checkpoint format, and
loading function.  It depends only on NumPy, PyTorch, and the Python standard
library.  States use the canonical ordering ``x = [p, q]``.

SpAE is trained with the reconstruction mean-square error

    mean((decode(encode(x)) - x) ** 2).

The blind target is never accepted by the training API.  Only validation
reconstruction MSE selects ``model_best.pt``.
"""

from __future__ import annotations

import csv
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Union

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


def _activation(name: str) -> Callable[[torch.Tensor], torch.Tensor]:
    functions: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
        "sigmoid": torch.sigmoid,
        "tanh": torch.tanh,
        "relu": torch.relu,
        "elu": torch.nn.functional.elu,
    }
    try:
        return functions[name.lower()]
    except KeyError as error:
        raise ValueError(f"unsupported activation: {name!r}") from error


class _GradientShear(nn.Module):
    """One analytically invertible canonical shear in ``[p, q]`` coordinates."""

    def __init__(self, degrees_of_freedom: int, width: int, activation: str, update: str) -> None:
        super().__init__()
        if update not in {"p", "q"}:
            raise ValueError("update must be 'p' or 'q'")
        self.update = update
        self.activation = _activation(activation)
        self.kernel = nn.Parameter(1e-3 * torch.randn(degrees_of_freedom, width))
        self.amplitude = nn.Parameter(1e-3 * torch.randn(width))
        self.bias = nn.Parameter(torch.zeros(width))

    def gradient(self, coordinates: torch.Tensor) -> torch.Tensor:
        hidden = self.activation(coordinates @ self.kernel + self.bias)
        return (hidden * self.amplitude) @ self.kernel.T

    def forward(self, p: torch.Tensor, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.update == "p":
            return p + self.gradient(q), q
        return p, q + self.gradient(p)

    def inverse(self, p: torch.Tensor, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.update == "p":
            return p - self.gradient(q), q
        return p, q - self.gradient(p)


class SymplecticityPreservingAutoencoder(nn.Module):
    """SpAE: a symplecticity-preserving autoencoder.

    The full nonlinear transformation is symplectic by construction. Encoding
    retains the first canonical pairs. Decoding zero-pads discarded pairs and
    applies the exact inverse shears in reverse order.
    """

    def __init__(
        self,
        full_dimension: int,
        latent_dimension: int,
        layers: int,
        width: int,
        activation: str,
    ) -> None:
        super().__init__()
        if full_dimension % 2 or latent_dimension % 2:
            raise ValueError("full_dimension and latent_dimension must be even")
        if not 0 < latent_dimension < full_dimension:
            raise ValueError("latent_dimension must be positive and smaller than full_dimension")
        if layers < 1 or width < 1:
            raise ValueError("layers and width must be positive")
        self.full_dimension = int(full_dimension)
        self.latent_dimension = int(latent_dimension)
        self.full_dof = self.full_dimension // 2
        self.latent_dof = self.latent_dimension // 2
        self.layers = nn.ModuleList(
            _GradientShear(
                self.full_dof,
                int(width),
                activation,
                "p" if index % 2 == 0 else "q",
            )
            for index in range(int(layers))
        )

    def transform(self, states: torch.Tensor) -> torch.Tensor:
        self._check_dimension(states, self.full_dimension, "states")
        p, q = states[..., : self.full_dof], states[..., self.full_dof :]
        for layer in self.layers:
            p, q = layer(p, q)
        return torch.cat((p, q), dim=-1)

    def inverse_transform(self, transformed: torch.Tensor) -> torch.Tensor:
        self._check_dimension(transformed, self.full_dimension, "transformed states")
        p, q = transformed[..., : self.full_dof], transformed[..., self.full_dof :]
        for layer in reversed(self.layers):
            p, q = layer.inverse(p, q)
        return torch.cat((p, q), dim=-1)

    def encode(self, states: torch.Tensor) -> torch.Tensor:
        transformed = self.transform(states)
        return torch.cat(
            (
                transformed[..., : self.latent_dof],
                transformed[..., self.full_dof : self.full_dof + self.latent_dof],
            ),
            dim=-1,
        )

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        self._check_dimension(latent, self.latent_dimension, "latent states")
        p_latent, q_latent = latent[..., : self.latent_dof], latent[..., self.latent_dof :]
        padding = torch.zeros(
            (*latent.shape[:-1], self.full_dof - self.latent_dof),
            dtype=latent.dtype,
            device=latent.device,
        )
        transformed = torch.cat((p_latent, padding, q_latent, padding), dim=-1)
        return self.inverse_transform(transformed)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(states))

    @staticmethod
    def _check_dimension(values: torch.Tensor, expected: int, name: str) -> None:
        if values.shape[-1] != expected:
            raise ValueError(f"{name} must have last dimension {expected}, got {values.shape[-1]}")


@dataclass
class SpAETrainingResult:
    """Trained SpAE and validation-selected checkpoint information."""

    model: SymplecticityPreservingAutoencoder
    best_iteration: int
    best_validation_loss: float
    history: list[dict[str, Union[float, int]]]
    output_dir: Path


def train_spae(
    train_trajectories: np.ndarray,
    validation_trajectories: np.ndarray,
    model_config: dict[str, Any],
    *,
    seed: int,
    device: Union[str, torch.device],
    output_dir: PathLike,
) -> SpAETrainingResult:
    """Train SpAE with reconstruction MSE and validation-only model selection."""
    _seed_everything(seed)
    resolved_device = torch.device(device)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    train_rows = _flatten_trajectories(train_trajectories)
    validation_rows = _flatten_trajectories(validation_trajectories)
    if train_rows.shape[1] != validation_rows.shape[1]:
        raise ValueError("training and validation state dimensions must match")

    model = SymplecticityPreservingAutoencoder(
        full_dimension=train_rows.shape[1],
        latent_dimension=int(model_config["latent_dimension"]),
        layers=int(model_config["layers"]),
        width=int(model_config["width"]),
        activation=str(model_config["activation"]),
    ).to(device=resolved_device, dtype=torch.float32)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(model_config["learning_rate"]))
    iterations = _positive_int(model_config, "iterations")
    batch_size = _positive_int(model_config, "batch_size")
    validation_interval = _positive_int(model_config, "validation_interval")
    patience = _positive_int(model_config, "patience")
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
        loss = torch.mean((model(batch) - batch).square())
        if not torch.isfinite(loss):
            raise FloatingPointError(f"SpAE produced a non-finite loss at iteration {iteration}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if iteration % validation_interval != 0 and iteration != iterations:
            continue
        validation_loss = _reconstruction_mse(
            model, validation_rows, resolved_device, max(batch_size, 1024)
        )
        history.append(
            {
                "iteration": iteration,
                "train_reconstruction_mse": float(loss.detach().cpu()),
                "validation_reconstruction_mse": validation_loss,
            }
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_iteration = iteration
            no_improvement = 0
            _atomic_torch_save(
                {
                    "model_state": model.state_dict(),
                    "model_config": dict(model_config),
                    "full_dimension": int(train_rows.shape[1]),
                    "method": "SpAE",
                    "method_name": "Symplecticity-Preserving Autoencoder",
                    "seed": seed,
                    "iteration": iteration,
                    "validation_reconstruction_mse": best_loss,
                },
                destination / "model_best.pt",
            )
        else:
            no_improvement += 1
            if no_improvement >= patience:
                break

    checkpoint_path = destination / "model_best.pt"
    if best_iteration < 0 or not checkpoint_path.is_file():
        raise RuntimeError("SpAE training finished without a valid checkpoint")
    checkpoint = torch.load(checkpoint_path, map_location=resolved_device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    _write_history(history, destination / "history.csv")
    _atomic_json_dump(
        {
            "method": "SpAE",
            "method_name": "Symplecticity-Preserving Autoencoder",
            "seed": seed,
            "loss": "reconstruction_mse",
            "selection_split": "validation_only",
            "blind_target_used": False,
            "best_iteration": best_iteration,
            "best_validation_reconstruction_mse": best_loss,
            "elapsed_seconds": perf_counter() - started,
            "model_config": model_config,
        },
        destination / "training_metadata.json",
    )
    return SpAETrainingResult(model, best_iteration, best_loss, history, destination)


def load_spae(
    checkpoint_path: PathLike,
    *,
    device: Union[str, torch.device] = "cpu",
) -> tuple[SymplecticityPreservingAutoencoder, dict[str, Any]]:
    """Rebuild SpAE from a checkpoint written by ``train_spae``."""
    path = Path(checkpoint_path)
    resolved_device = torch.device(device)
    checkpoint = torch.load(path, map_location=resolved_device, weights_only=False)
    if checkpoint.get("method") != "SpAE":
        raise ValueError("checkpoint is not a SpAE checkpoint")
    config = dict(checkpoint["model_config"])
    full_dimension = int(checkpoint.get("full_dimension", _infer_full_dimension(checkpoint)))
    model = SymplecticityPreservingAutoencoder(
        full_dimension=full_dimension,
        latent_dimension=int(config["latent_dimension"]),
        layers=int(config["layers"]),
        width=int(config["width"]),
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


def _positive_int(config: dict[str, Any], name: str) -> int:
    value = int(config[name])
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return value


def _infer_full_dimension(checkpoint: dict[str, Any]) -> int:
    for name, value in checkpoint["model_state"].items():
        if name.endswith("layers.0.kernel") and value.ndim == 2:
            return 2 * int(value.shape[0])
    raise ValueError("checkpoint does not contain an inferable full state dimension")


__all__ = [
    "SpAETrainingResult",
    "SymplecticityPreservingAutoencoder",
    "load_spae",
    "train_spae",
]
