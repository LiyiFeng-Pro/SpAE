"""WSAE 和 HNN 共用的全连接网络与标准辛矩阵。"""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import nn


def _activation(name: str) -> nn.Module:
    activations = {"tanh": nn.Tanh, "relu": nn.ReLU, "elu": nn.ELU, "sigmoid": nn.Sigmoid}
    try:
        return activations[name.lower()]()
    except KeyError as error:
        raise ValueError(f"unsupported activation: {name!r}") from error


def make_mlp(widths: Iterable[int], activation: str) -> nn.Sequential:
    sizes = [int(value) for value in widths]
    if len(sizes) < 2 or any(value < 1 for value in sizes):
        raise ValueError("MLP widths must contain at least two positive dimensions")
    modules: list[nn.Module] = []
    for index, (in_features, out_features) in enumerate(zip(sizes[:-1], sizes[1:])):
        modules.append(nn.Linear(in_features, out_features))
        if index != len(sizes) - 2:
            modules.append(_activation(activation))
    return nn.Sequential(*modules)


def canonical_j_pq(dimension: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """返回与 [p, q] 顺序一致的矩阵 J。哈密顿方程写作 dz/dt = J grad(H)。"""
    if dimension % 2:
        raise ValueError("Hamiltonian state dimension must be even")
    half = dimension // 2
    matrix = torch.zeros((dimension, dimension), device=device, dtype=dtype)
    eye = torch.eye(half, device=device, dtype=dtype)
    matrix[:half, half:] = -eye
    matrix[half:, :half] = eye
    return matrix
