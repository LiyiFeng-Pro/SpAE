"""Small shared helpers used by data generation and experiment orchestration."""

from __future__ import annotations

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


__all__ = ["atomic_json_dump", "resolve_device", "seed_everything", "torch_dtype"]
