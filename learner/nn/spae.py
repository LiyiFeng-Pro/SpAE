"""SpAE 的可逆辛变换、成对截断和零填充解码。状态排列为 [p, q]。"""

from __future__ import annotations

from typing import Callable

import torch
from torch import nn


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
    """每层只更新 p 或 q。逆映射直接减去同一个梯度项。"""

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
        # 两次线性变换共用同一个核矩阵及其转置。这使梯度项的雅可比矩阵对称。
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
    """SpAE 在可逆辛变换后的坐标中保留前 k 对动量和位置。"""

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
        """编码端的全维变换。对应论文中的 Y = T_θ^{-1}(X)。"""
        self._check_dimension(states, self.full_dimension, "states")
        p, q = states[..., : self.full_dof], states[..., self.full_dof :]
        for layer in self.layers:
            p, q = layer(p, q)
        return torch.cat((p, q), dim=-1)

    def inverse_transform(self, transformed: torch.Tensor) -> torch.Tensor:
        """解码端的全维变换 T_θ。按相反顺序逐层求逆。"""
        self._check_dimension(transformed, self.full_dimension, "transformed states")
        p, q = transformed[..., : self.full_dof], transformed[..., self.full_dof :]
        for layer in reversed(self.layers):
            p, q = layer.inverse(p, q)
        return torch.cat((p, q), dim=-1)

    def encode(self, states: torch.Tensor) -> torch.Tensor:
        """从变换后的 [p, q] 中分别取前 k 个分量。"""
        p, q = self.transform(states).chunk(2, dim=-1)
        k = self.latent_dof
        return torch.cat((p[..., :k], q[..., :k]), dim=-1)

    def discarded_coordinates(self, states: torch.Tensor) -> torch.Tensor:
        """取出截断时丢弃的两段坐标。其余坐标在 Y - P Y 中均为零。"""
        p, q = self.transform(states).chunk(2, dim=-1)
        k = self.latent_dof
        return torch.cat((p[..., k:], q[..., k:]), dim=-1)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """分别为 p 和 q 补零后再做全维逆变换。"""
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
