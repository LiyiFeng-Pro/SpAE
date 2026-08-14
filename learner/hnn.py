"""Self-contained Hamiltonian neural network, training, and rollout code.

The module has no dependency on private project modules under ``src/``.  It
contains the scalar Hamiltonian network, canonical vector field, symplectic
time integrators, train-only latent normalization, validation-selected
training loop, checkpoint artifacts, and blind-target rollout used by all
three experiments.

Latent states use the convention ``z = [p, q]``.  Training minimizes the
unchanged one-step mean-square prediction error.  Checkpoint selection uses
only the validation one-step MSE.
"""

from __future__ import annotations

import csv
import json
import os
import random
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


def _activation(name: str) -> nn.Module:
    activations = {"tanh": nn.Tanh, "elu": nn.ELU, "relu": nn.ReLU, "sigmoid": nn.Sigmoid}
    try:
        return activations[name.lower()]()
    except KeyError as error:
        raise ValueError(f"unsupported activation: {name!r}") from error


def canonical_j_pq(
    dimension: int, *, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Return ``J`` such that ``z_dot = J grad(H)`` for ``z = [p, q]``."""
    if dimension % 2:
        raise ValueError("Hamiltonian state dimension must be even")
    half = dimension // 2
    matrix = torch.zeros((dimension, dimension), device=device, dtype=dtype)
    eye = torch.eye(half, device=device, dtype=dtype)
    matrix[:half, half:] = -eye
    matrix[half:, :half] = eye
    return matrix


class HamiltonianNeuralNetwork(nn.Module):
    """A scalar energy MLP whose gradient defines a Hamiltonian vector field."""

    def __init__(self, dimension: int, layers: int, width: int, activation: str) -> None:
        super().__init__()
        if dimension % 2:
            raise ValueError("Hamiltonian state dimension must be even")
        if dimension < 2 or layers < 1 or width < 1:
            raise ValueError("dimension, layers, and width must be positive")
        self.dimension = int(dimension)
        widths = [self.dimension] + [int(width)] * int(layers) + [1]
        modules: list[nn.Module] = []
        for index, (in_features, out_features) in enumerate(zip(widths[:-1], widths[1:])):
            modules.append(nn.Linear(in_features, out_features))
            if index != len(widths) - 2:
                modules.append(_activation(activation))
        self.energy_network = nn.Sequential(*modules)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def energy(self, states: torch.Tensor) -> torch.Tensor:
        self._check_states(states)
        return self.energy_network(states).squeeze(-1)

    def vector_field(self, states: torch.Tensor, create_graph: bool = True) -> torch.Tensor:
        """Evaluate ``J grad(H)`` at a batch of states."""
        self._check_states(states)
        with torch.enable_grad():
            differentiable_states = (
                states.requires_grad_(True)
                if create_graph
                else states.detach().requires_grad_(True)
            )
            gradient = torch.autograd.grad(
                self.energy(differentiable_states).sum(),
                differentiable_states,
                create_graph=create_graph,
            )[0]
        matrix = canonical_j_pq(
            self.dimension, device=differentiable_states.device, dtype=differentiable_states.dtype
        )
        return gradient @ matrix.T

    def step(
        self,
        states: torch.Tensor,
        dt: float,
        method: str = "gauss_legendre_2",
        fixed_point_iterations: int = 5,
        create_graph: bool = True,
    ) -> torch.Tensor:
        """Advance one latent step with an implicit symplectic integrator.

        ``gauss_legendre_2`` is the fourth-order, two-stage Gauss--Legendre
        method used by the paper configs.  ``implicit_midpoint`` is provided as
        the lower-cost second-order alternative.  A fixed iteration count keeps
        both training and inference deterministic.
        """
        self._check_states(states)
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be a positive finite number")
        if fixed_point_iterations < 1:
            raise ValueError("fixed_point_iterations must be positive")
        if method == "implicit_midpoint":
            next_state = states + float(dt) * self.vector_field(
                states, create_graph=create_graph
            )
            for _ in range(int(fixed_point_iterations)):
                midpoint = 0.5 * (states + next_state)
                next_state = states + float(dt) * self.vector_field(
                    midpoint, create_graph=create_graph
                )
            return next_state
        if method != "gauss_legendre_2":
            raise ValueError("method must be 'implicit_midpoint' or 'gauss_legendre_2'")

        root_three = float(np.sqrt(3.0))
        a11 = a22 = 0.25
        a12 = 0.25 - root_three / 6.0
        a21 = 0.25 + root_three / 6.0
        field = self.vector_field(states, create_graph=create_graph)
        first, second = field, field
        for _ in range(int(fixed_point_iterations)):
            stage_one = states + float(dt) * (a11 * first + a12 * second)
            stage_two = states + float(dt) * (a21 * first + a22 * second)
            first = self.vector_field(stage_one, create_graph=create_graph)
            second = self.vector_field(stage_two, create_graph=create_graph)
        return states + 0.5 * float(dt) * (first + second)

    def _check_states(self, states: torch.Tensor) -> None:
        if states.shape[-1] != self.dimension:
            raise ValueError(
                f"states must have last dimension {self.dimension}, got {states.shape[-1]}"
            )


@dataclass
class LatentNormalizer:
    """Train-only affine normalization in latent coordinates.

    ``symplectic_pair`` uses reciprocal scales for each canonical pair and
    therefore preserves the canonical form.  ``global_rms`` uses one scale for
    all components.  Means and scales are fitted from training trajectories
    only and are saved beside the HNN checkpoint.
    """

    mode: str
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(
        cls,
        train_latent: np.ndarray,
        mode: str = "symplectic_pair",
        epsilon: float = 1e-12,
    ) -> "LatentNormalizer":
        values = np.asarray(train_latent, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] % 2:
            raise ValueError("train_latent must have non-empty shape [samples, 2r]")
        if not np.isfinite(values).all():
            raise ValueError("train_latent must contain only finite values")
        mean = values.mean(axis=0, keepdims=True)
        centered = values - mean
        if mode == "global_rms":
            scalar = max(float(np.sqrt(np.mean(centered**2))), float(epsilon))
            scale = np.full((1, values.shape[1]), scalar)
        elif mode == "symplectic_pair":
            half = values.shape[1] // 2
            std_p = np.maximum(np.std(centered[:, :half], axis=0, keepdims=True), epsilon)
            std_q = np.maximum(np.std(centered[:, half:], axis=0, keepdims=True), epsilon)
            scale_p = np.sqrt(std_p / std_q)
            scale = np.concatenate((scale_p, 1.0 / scale_p), axis=1)
        else:
            raise ValueError("mode must be 'global_rms' or 'symplectic_pair'")
        return cls(mode=mode, mean=mean, scale=scale)

    def encode(self, values: np.ndarray) -> np.ndarray:
        array = np.asarray(values, dtype=np.float64)
        self._check_dimension(array)
        return (array - self.mean) / self.scale

    def decode(self, values: np.ndarray) -> np.ndarray:
        array = np.asarray(values, dtype=np.float64)
        self._check_dimension(array)
        return array * self.scale + self.mean

    def save(self, output_dir: PathLike) -> None:
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        _atomic_numpy_save(self.mean, destination / "normalizer_mean.npy")
        _atomic_numpy_save(self.scale, destination / "normalizer_scale.npy")

    @classmethod
    def load(cls, output_dir: PathLike, mode: str) -> "LatentNormalizer":
        source = Path(output_dir)
        mean = np.load(source / "normalizer_mean.npy", allow_pickle=False)
        scale = np.load(source / "normalizer_scale.npy", allow_pickle=False)
        normalizer = cls(mode=mode, mean=mean, scale=scale)
        normalizer._validate_parameters()
        return normalizer

    def _check_dimension(self, values: np.ndarray) -> None:
        self._validate_parameters()
        if values.shape[-1] != self.mean.shape[1]:
            raise ValueError(
                f"latent values must have last dimension {self.mean.shape[1]}, "
                f"got {values.shape[-1]}"
            )

    def _validate_parameters(self) -> None:
        if self.mean.ndim != 2 or self.mean.shape[0] != 1 or self.scale.shape != self.mean.shape:
            raise ValueError("normalizer mean and scale must have matching shape [1, dimension]")
        if not np.isfinite(self.mean).all() or not np.isfinite(self.scale).all():
            raise ValueError("normalizer parameters must be finite")
        if np.any(self.scale <= 0.0):
            raise ValueError("normalizer scales must be positive")


def _atomic_numpy_save(array: np.ndarray, destination: Path) -> None:
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, array, allow_pickle=False)
    os.replace(temporary, destination)


@dataclass
class HNNTrainingResult:
    """HNN, train-only normalizer, and validation checkpoint information."""

    model: HamiltonianNeuralNetwork
    normalizer: LatentNormalizer
    best_iteration: int
    best_validation_loss: float
    history: list[dict[str, Union[float, int]]]
    output_dir: Path


def train_hnn(
    train_latent: np.ndarray,
    validation_latent: np.ndarray,
    hnn_config: dict[str, Any],
    *,
    dt: float,
    seed: int,
    device: Union[str, torch.device],
    output_dir: PathLike,
    normalizer_mode: str = "symplectic_pair",
) -> HNNTrainingResult:
    """Train on consecutive latent pairs and select by validation one-step MSE."""
    train = np.asarray(train_latent, dtype=np.float64)
    validation = np.asarray(validation_latent, dtype=np.float64)
    _validate_latent_trajectories(train, validation)
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be a positive finite number")
    _seed_everything(seed)
    resolved_device = torch.device(device)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    normalizer = LatentNormalizer.fit(
        train.reshape(-1, train.shape[-1]), mode=normalizer_mode
    )
    normalizer.save(destination)
    train_values = normalizer.encode(train)
    validation_values = normalizer.encode(validation)
    train_input, train_target = _consecutive_pairs(train_values)
    validation_input, validation_target = _consecutive_pairs(validation_values)

    model = HamiltonianNeuralNetwork(
        dimension=train.shape[-1],
        layers=int(hnn_config["layers"]),
        width=int(hnn_config["width"]),
        activation=str(hnn_config["activation"]),
    ).to(device=resolved_device, dtype=torch.float32)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(hnn_config["learning_rate"]))
    rng = np.random.default_rng(seed)
    method = str(hnn_config.get("integrator", "gauss_legendre_2"))
    fixed_point_iterations = int(hnn_config.get("fixed_point_iterations", 5))
    iterations = _positive_config_int(hnn_config, "iterations")
    batch_size = _positive_config_int(hnn_config, "batch_size")
    validation_interval = _positive_config_int(hnn_config, "validation_interval")
    patience = _positive_config_int(hnn_config, "patience")
    best_loss = float("inf")
    best_iteration = -1
    no_improvement = 0
    history: list[dict[str, Union[float, int]]] = []
    started = perf_counter()

    for iteration in range(1, iterations + 1):
        indices = rng.integers(0, len(train_input), size=min(batch_size, len(train_input)))
        current = torch.as_tensor(train_input[indices], dtype=torch.float32, device=resolved_device)
        next_true = torch.as_tensor(
            train_target[indices], dtype=torch.float32, device=resolved_device
        )
        model.train()
        optimizer.zero_grad(set_to_none=True)
        next_predicted = model.step(
            current,
            dt,
            method=method,
            fixed_point_iterations=fixed_point_iterations,
            create_graph=True,
        )
        loss = torch.mean((next_predicted - next_true).square())
        if not torch.isfinite(loss):
            raise FloatingPointError(f"HNN produced a non-finite loss at iteration {iteration}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if iteration % validation_interval != 0 and iteration != iterations:
            continue
        validation_loss = _evaluate_one_step(
            model,
            validation_input,
            validation_target,
            dt=dt,
            method=method,
            fixed_point_iterations=fixed_point_iterations,
            device=resolved_device,
            batch_size=max(1, min(batch_size, 2048)),
        )
        history.append(
            {
                "iteration": iteration,
                "train_one_step_mse": float(loss.detach().cpu()),
                "validation_one_step_mse": validation_loss,
            }
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_iteration = iteration
            no_improvement = 0
            _atomic_torch_save(
                {
                    "model_state": model.state_dict(),
                    "method": "HNN",
                    "dimension": int(train.shape[-1]),
                    "seed": seed,
                    "iteration": iteration,
                    "validation_one_step_mse": validation_loss,
                    "normalizer_mode": normalizer_mode,
                    "hnn_config": dict(hnn_config),
                    "dt": float(dt),
                },
                destination / "model_best.pt",
            )
        else:
            no_improvement += 1
            if no_improvement >= patience:
                break

    checkpoint_path = destination / "model_best.pt"
    if best_iteration < 0 or not checkpoint_path.is_file():
        raise RuntimeError("HNN training finished without a valid checkpoint")
    checkpoint = torch.load(checkpoint_path, map_location=resolved_device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    elapsed_seconds = perf_counter() - started
    _write_history(history, destination / "history.csv")
    _atomic_json_dump(
        {
            "method": "HNN",
            "seed": seed,
            "selection_split": "validation_only",
            "blind_target_used": False,
            "best_iteration": best_iteration,
            "best_validation_one_step_mse": best_loss,
            "elapsed_seconds": elapsed_seconds,
            "normalizer_mode": normalizer_mode,
            "hnn_config": hnn_config,
            "time_step": dt,
        },
        destination / "training_metadata.json",
    )
    return HNNTrainingResult(
        model, normalizer, best_iteration, best_loss, history, destination
    )


def _consecutive_pairs(trajectories: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    current = trajectories[:, :-1].reshape(-1, trajectories.shape[-1])
    target = trajectories[:, 1:].reshape(-1, trajectories.shape[-1])
    if len(current) == 0:
        raise ValueError("at least two frames are required to train an HNN")
    return current, target


def _evaluate_one_step(
    model: HamiltonianNeuralNetwork,
    current: np.ndarray,
    target: np.ndarray,
    *,
    dt: float,
    method: str,
    fixed_point_iterations: int,
    device: torch.device,
    batch_size: int,
) -> float:
    model.eval()
    sum_squared_error = 0.0
    number = 0
    for start in range(0, len(current), batch_size):
        state = torch.as_tensor(
            current[start : start + batch_size], dtype=torch.float32, device=device
        )
        target_state = torch.as_tensor(
            target[start : start + batch_size], dtype=torch.float32, device=device
        )
        predicted = model.step(
            state,
            dt,
            method=method,
            fixed_point_iterations=fixed_point_iterations,
            create_graph=False,
        )
        sum_squared_error += float((predicted - target_state).square().sum().detach().cpu())
        number += predicted.numel()
    return sum_squared_error / max(number, 1)


def rollout_hnn(
    model: HamiltonianNeuralNetwork,
    normalizer: LatentNormalizer,
    initial_latent: np.ndarray,
    frames: int,
    dt: float,
    hnn_config: dict[str, Any],
) -> np.ndarray:
    """Roll one held-out initial state forward and return physical latent units."""
    if frames < 1:
        raise ValueError("frames must be positive")
    device = next(model.parameters()).device
    initial = np.asarray(initial_latent, dtype=np.float64)
    if initial.ndim != 1 or initial.shape[0] != model.dimension:
        raise ValueError(f"initial_latent must have shape [{model.dimension}]")
    normalized_initial = normalizer.encode(initial.reshape(1, -1))
    state = torch.as_tensor(normalized_initial, dtype=torch.float32, device=device)
    predictions = [normalized_initial[0]]
    model.eval()
    method = str(hnn_config.get("integrator", "gauss_legendre_2"))
    fixed_point_iterations = int(hnn_config.get("fixed_point_iterations", 5))
    for _ in range(1, frames):
        state = model.step(
            state.detach(),
            dt,
            method=method,
            fixed_point_iterations=fixed_point_iterations,
            create_graph=False,
        ).detach()
        if not torch.isfinite(state).all():
            raise FloatingPointError("HNN rollout produced a non-finite state")
        predictions.append(state.cpu().numpy()[0])
    return normalizer.decode(np.asarray(predictions))


def load_hnn(
    checkpoint_path: PathLike,
    *,
    device: Union[str, torch.device] = "cpu",
) -> tuple[HamiltonianNeuralNetwork, LatentNormalizer, dict[str, Any]]:
    """Rebuild an HNN and normalizer from a checkpoint written by ``train_hnn``."""
    path = Path(checkpoint_path)
    resolved_device = torch.device(device)
    checkpoint = torch.load(path, map_location=resolved_device, weights_only=False)
    config = dict(checkpoint["hnn_config"])
    dimension = int(checkpoint.get("dimension", _infer_dimension(checkpoint["model_state"])))
    model = HamiltonianNeuralNetwork(
        dimension=dimension,
        layers=int(config["layers"]),
        width=int(config["width"]),
        activation=str(config["activation"]),
    ).to(device=resolved_device, dtype=torch.float32)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    normalizer = LatentNormalizer.load(path.parent, mode=str(checkpoint["normalizer_mode"]))
    return model, normalizer, checkpoint


def _infer_dimension(state_dict: dict[str, torch.Tensor]) -> int:
    for name, value in state_dict.items():
        if name.endswith("energy_network.0.weight") and value.ndim == 2:
            return int(value.shape[1])
    raise ValueError("checkpoint does not contain the HNN input dimension")


def _validate_latent_trajectories(train: np.ndarray, validation: np.ndarray) -> None:
    if train.ndim != 3 or validation.ndim != 3:
        raise ValueError(
            "train_latent and validation_latent must have shape [trajectories, frames, dimension]"
        )
    if train.shape[0] == 0 or validation.shape[0] == 0:
        raise ValueError("training and validation trajectory sets must not be empty")
    if train.shape[1] < 2 or validation.shape[1] < 2:
        raise ValueError("training and validation trajectories need at least two frames")
    if train.shape[-1] != validation.shape[-1] or train.shape[-1] % 2:
        raise ValueError("training and validation must share one even latent dimension")
    if not np.isfinite(train).all() or not np.isfinite(validation).all():
        raise ValueError("latent trajectories must contain only finite values")


def _positive_config_int(config: dict[str, Any], name: str) -> int:
    value = int(config[name])
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return value


__all__ = [
    "HNNTrainingResult",
    "HamiltonianNeuralNetwork",
    "LatentNormalizer",
    "canonical_j_pq",
    "load_hnn",
    "rollout_hnn",
    "train_hnn",
]
