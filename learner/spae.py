"""SpAE 的训练目标、验证集选模与权重加载。网络结构见 nn/spae.py。"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from pathlib import Path
from time import perf_counter
from typing import Any, Union

import numpy as np
import torch

from .common import (
    atomic_json_dump,
    atomic_torch_save,
    flatten_trajectories,
    positive_int,
    seed_everything,
    write_history,
)
from .nn.spae import SymplecticityPreservingAutoencoder

PathLike = Union[str, Path]
SPAE_LOSSES = {"reconstruction": "reconstruction_mse", "truncation": "truncation_fro"}


def _residual(
    model: SymplecticityPreservingAutoencoder, states: torch.Tensor, loss: str
) -> torch.Tensor:
    if loss == "reconstruction":
        return model(states) - states
    if loss == "truncation":
        return model.discarded_coordinates(states)
    raise ValueError("SpAE loss must be 'reconstruction' or 'truncation'")


def spae_loss(
    model: SymplecticityPreservingAutoencoder,
    states: torch.Tensor,
    loss: str = "reconstruction",
) -> torch.Tensor:
    """重建用原仓库的 MSE。截断用论文第 3.3 节的 Frobenius 范数。"""
    residual = _residual(model, states, loss)
    if loss == "reconstruction":
        return torch.mean(residual.square())
    # 对所有快照的残差一起求二范数即为矩阵的 Frobenius 范数。
    return torch.linalg.vector_norm(residual)


@torch.no_grad()
def _validation_loss(
    model: SymplecticityPreservingAutoencoder,
    rows: np.ndarray,
    device: torch.device,
    batch_size: int,
    loss: str,
) -> float:
    model.eval()
    total = 0.0
    for start in range(0, len(rows), batch_size):
        batch = torch.as_tensor(
            rows[start : start + batch_size], dtype=torch.float32, device=device
        )
        residual = _residual(model, batch, loss)
        total += float(residual.square().sum().cpu())
    # 先累加整个验证集的平方和。直接平均各批的范数会随分批方式改变。
    return total / rows.size if loss == "reconstruction" else sqrt(total)


@dataclass
class SpAETrainingResult:
    """验证集上最优的 SpAE 及其训练记录。"""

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
    """在训练集上优化所选目标。用验证集上的同一目标选择权重。"""
    objective = model_config.get("loss", "reconstruction")
    if objective not in SPAE_LOSSES:
        raise ValueError("SpAE loss must be 'reconstruction' or 'truncation'")
    metric = SPAE_LOSSES[objective]
    model_config = {**model_config, "loss": objective}
    seed_everything(seed)
    resolved_device = torch.device(device)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    train_rows = flatten_trajectories(train_trajectories)
    validation_rows = flatten_trajectories(validation_trajectories)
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
    iterations = positive_int(model_config, "iterations")
    batch_size = positive_int(model_config, "batch_size")
    validation_interval = positive_int(model_config, "validation_interval")
    patience = positive_int(model_config, "patience")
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
        loss = spae_loss(model, batch, objective)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"SpAE produced a non-finite loss at iteration {iteration}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if iteration % validation_interval != 0 and iteration != iterations:
            continue
        validation_loss = _validation_loss(
            model, validation_rows, resolved_device, max(batch_size, 1024), objective
        )
        history.append(
            {
                "iteration": iteration,
                f"train_{metric}": float(loss.detach().cpu()),
                f"validation_{metric}": validation_loss,
            }
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_iteration = iteration
            no_improvement = 0
            atomic_torch_save(
                {
                    "model_state": model.state_dict(),
                    "model_config": dict(model_config),
                    "full_dimension": int(train_rows.shape[1]),
                    "method": "SpAE",
                    "method_name": "Symplecticity-Preserving Autoencoder",
                    "seed": seed,
                    "iteration": iteration,
                    "loss": metric,
                    f"validation_{metric}": best_loss,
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
    write_history(history, destination / "history.csv")
    atomic_json_dump(
        {
            "method": "SpAE",
            "method_name": "Symplecticity-Preserving Autoencoder",
            "seed": seed,
            "loss": metric,
            "selection_split": "validation_only",
            "blind_target_used": False,
            "best_iteration": best_iteration,
            f"best_validation_{metric}": best_loss,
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
    """根据保存的网络配置恢复结构和权重。两种训练目标共用相同的网络。"""
    path = Path(checkpoint_path)
    resolved_device = torch.device(device)
    checkpoint = torch.load(path, map_location=resolved_device, weights_only=False)
    if checkpoint.get("method") != "SpAE":
        raise ValueError("checkpoint is not a SpAE checkpoint")
    config = dict(checkpoint["model_config"])
    # 旧权重可能没有记录输入维数。此时从第一个剪切层的核矩阵推断。
    full_dimension = checkpoint.get("full_dimension")
    if full_dimension is None:
        full_dimension = _infer_full_dimension(checkpoint)
    model = SymplecticityPreservingAutoencoder(
        full_dimension=int(full_dimension),
        latent_dimension=int(config["latent_dimension"]),
        layers=int(config["layers"]),
        width=int(config["width"]),
        activation=str(config["activation"]),
    ).to(device=resolved_device, dtype=torch.float32)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def _infer_full_dimension(checkpoint: dict[str, Any]) -> int:
    for name, value in checkpoint["model_state"].items():
        if name.endswith("layers.0.kernel") and value.ndim == 2:
            return 2 * int(value.shape[0])
    raise ValueError("checkpoint does not contain an inferable full state dimension")


__all__ = [
    "SPAE_LOSSES",
    "SpAETrainingResult",
    "SymplecticityPreservingAutoencoder",
    "load_spae",
    "spae_loss",
    "train_spae",
]
