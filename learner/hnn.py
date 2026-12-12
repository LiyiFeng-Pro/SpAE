"""潜变量归一化、HNN 一步预测训练和多步预测。网络结构见 nn/hnn.py。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Union

import numpy as np
import torch

from .common import (
    atomic_json_dump,
    atomic_torch_save,
    positive_int,
    seed_everything,
    write_history,
)
from .nn.hnn import HamiltonianNeuralNetwork
from .nn.layers import canonical_j_pq

PathLike = Union[str, Path]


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
    seed_everything(seed)
    resolved_device = torch.device(device)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    # 验证和预测都沿用训练轨迹的均值与尺度。
    normalizer = LatentNormalizer.fit(train.reshape(-1, train.shape[-1]), mode=normalizer_mode)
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
    iterations = positive_int(hnn_config, "iterations")
    batch_size = positive_int(hnn_config, "batch_size")
    validation_interval = positive_int(hnn_config, "validation_interval")
    patience = positive_int(hnn_config, "patience")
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
        # 两种 SpAE 目标共用同一个潜空间一步预测损失。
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
            atomic_torch_save(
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
    write_history(history, destination / "history.csv")
    atomic_json_dump(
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
    return HNNTrainingResult(model, normalizer, best_iteration, best_loss, history, destination)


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


__all__ = [
    "HNNTrainingResult",
    "HamiltonianNeuralNetwork",
    "LatentNormalizer",
    "canonical_j_pq",
    "load_hnn",
    "rollout_hnn",
    "train_hnn",
]
