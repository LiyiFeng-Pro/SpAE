"""各系统共用的随机种子、设备、数据检查和训练记录读写。"""

from __future__ import annotations

import csv
import json
import os
import random
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def atomic_json_dump(payload: dict[str, Any], destination: Union[str, Path]) -> Path:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, destination)
    return destination


def resolve_device(requested: Optional[str]) -> torch.device:
    if requested in (None, "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def torch_dtype(config: dict[str, Any]) -> torch.dtype:
    try:
        return {"float32": torch.float32, "float64": torch.float64}[config["dtype"]]
    except KeyError as error:
        raise ValueError("dtype must be 'float32' or 'float64'") from error


def atomic_torch_save(payload: object, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, destination)


def write_history(rows: list[dict[str, Union[float, int]]], destination: Path) -> None:
    if not rows:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, destination)


def flatten_trajectories(trajectories: np.ndarray) -> np.ndarray:
    values = np.asarray(trajectories)
    if values.ndim != 3:
        raise ValueError("expected shape [trajectories, frames, state_dimension]")
    if values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("trajectory arrays must not be empty")
    if not np.isfinite(values).all():
        raise ValueError("trajectories must contain only finite values")
    return values.reshape(-1, values.shape[-1])


def positive_int(config: dict[str, Any], name: str) -> int:
    value = int(config[name])
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return value


__all__ = [
    "atomic_json_dump",
    "atomic_torch_save",
    "flatten_trajectories",
    "positive_int",
    "resolve_device",
    "seed_everything",
    "torch_dtype",
    "write_history",
]
