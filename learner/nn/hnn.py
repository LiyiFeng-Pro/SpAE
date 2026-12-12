"""潜空间 HNN。标量网络给出能量。能量梯度确定动力学。"""

from __future__ import annotations

import torch
from torch import nn

from ..integrator import symplectic_step
from .layers import canonical_j_pq, make_mlp


class HamiltonianNeuralNetwork(nn.Module):
    """用全连接网络表示标量能量 H(z)。"""

    def __init__(self, dimension: int, layers: int, width: int, activation: str) -> None:
        super().__init__()
        if dimension % 2:
            raise ValueError("Hamiltonian state dimension must be even")
        if dimension < 2 or layers < 1 or width < 1:
            raise ValueError("dimension, layers, and width must be positive")
        self.dimension = int(dimension)
        widths = [self.dimension] + [int(width)] * int(layers) + [1]
        self.energy_network = make_mlp(widths, activation)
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
        """状态按 [p, q] 排列。向量场为 [-∂H/∂q, ∂H/∂p]。"""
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
        """推进一个时间步。默认采用论文中的两级四阶 Gauss-Legendre 方法。"""
        self._check_states(states)
        return symplectic_step(
            self.vector_field, states, dt, method, fixed_point_iterations, create_graph
        )

    def _check_states(self, states: torch.Tensor) -> None:
        if states.shape[-1] != self.dimension:
            raise ValueError(
                f"states must have last dimension {self.dimension}, got {states.shape[-1]}"
            )
