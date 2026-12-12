"""晶格实验的 Hénon-ROM 网络。内部坐标顺序为 [q, p]。"""

from __future__ import annotations

import math

import torch
from torch import nn


class Potential(nn.Module):
    """Scalar ELU potential used by one Hénon layer."""

    def __init__(self, input_dimension: int, width: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dimension, width),
            nn.ELU(),
            nn.Linear(width, width),
            nn.ELU(),
            nn.Linear(width, 1, bias=False),
        )
        for layer in self.network:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.network(values).squeeze(-1)


class HenonLayer(nn.Module):
    """Four recurrent Hénon maps with an analytical inverse."""

    def __init__(self, degrees_of_freedom: int, width: int) -> None:
        super().__init__()
        self.degrees_of_freedom = int(degrees_of_freedom)
        self.potential = Potential(self.degrees_of_freedom, int(width))
        self.shift = nn.Parameter(torch.empty(self.degrees_of_freedom))
        bound = math.sqrt(3.0 / float(self.degrees_of_freedom))
        nn.init.uniform_(self.shift, -bound, bound)

    def _gradient(self, coordinates: torch.Tensor, *, create_graph: bool) -> torch.Tensor:
        with torch.enable_grad():
            values = (
                coordinates.requires_grad_(True)
                if create_graph
                else coordinates.detach().requires_grad_(True)
            )
            return torch.autograd.grad(
                self.potential(values).sum(), values, create_graph=create_graph
            )[0]

    def forward(self, states: torch.Tensor, *, create_graph: bool = True) -> torch.Tensor:
        first = states[..., : self.degrees_of_freedom]
        second = states[..., self.degrees_of_freedom :]
        for _ in range(4):
            new_second = -first + self._gradient(second, create_graph=create_graph)
            first, second = second + self.shift, new_second
        return torch.cat((first, second), dim=-1)

    def inverse(self, states: torch.Tensor, *, create_graph: bool = True) -> torch.Tensor:
        first = states[..., : self.degrees_of_freedom]
        second = states[..., self.degrees_of_freedom :]
        for _ in range(4):
            first = first - self.shift
            old_first = -second + self._gradient(first, create_graph=create_graph)
            second, first = first, old_first
        return torch.cat((first, second), dim=-1)


class GReflector(nn.Module):
    """Generalized symplectic reflector with an analytical inverse."""

    def __init__(self, dimension: int) -> None:
        super().__init__()
        if dimension % 2:
            raise ValueError("dimension must be even")
        self.half_dimension = dimension // 2
        self.scale = nn.Parameter(torch.empty(()))
        self.vector = nn.Parameter(torch.empty(dimension))
        nn.init.normal_(self.scale, std=1.0)
        nn.init.xavier_normal_(self.vector.reshape(-1, 1))

    def _update(self, states: torch.Tensor) -> torch.Tensor:
        state_times_j = torch.cat(
            (
                states[..., self.half_dimension :],
                -states[..., : self.half_dimension],
            ),
            dim=-1,
        )
        coefficient = (state_times_j @ self.vector).unsqueeze(-1)
        return self.scale * coefficient * self.vector

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return states + self._update(states)

    def inverse(self, states: torch.Tensor) -> torch.Tensor:
        return states - self._update(states)


class HenonROM(nn.Module):
    """Symplectic Hénon reducer and autonomous latent Hénon flow."""

    def __init__(
        self,
        full_dimension: int,
        latent_dimension: int,
        *,
        reducer_width: int,
        reducer_layers: int,
        reflectors: int,
        flow_width: int,
        flow_layers: int,
    ) -> None:
        super().__init__()
        if full_dimension % 2 or latent_dimension % 2:
            raise ValueError("full_dimension and latent_dimension must be even")
        if not 0 < latent_dimension < full_dimension:
            raise ValueError("latent_dimension must lie inside full_dimension")
        self.full_dimension = int(full_dimension)
        self.latent_dimension = int(latent_dimension)
        self.full_dof = self.full_dimension // 2
        self.latent_dof = self.latent_dimension // 2
        self.reducer = nn.ModuleList(
            HenonLayer(self.full_dof, reducer_width) for _ in range(int(reducer_layers))
        )
        self.reflectors = nn.ModuleList(
            GReflector(self.full_dimension) for _ in range(int(reflectors))
        )
        self.latent_flow = nn.ModuleList(
            HenonLayer(self.latent_dof, flow_width) for _ in range(int(flow_layers))
        )

    def encode(self, states_qp: torch.Tensor, *, create_graph: bool = True) -> torch.Tensor:
        transformed = states_qp
        for layer in self.reducer:
            transformed = layer(transformed, create_graph=create_graph)
        for layer in self.reflectors:
            transformed = layer(transformed)
        return torch.cat(
            (
                transformed[..., : self.latent_dof],
                transformed[..., self.full_dof : self.full_dof + self.latent_dof],
            ),
            dim=-1,
        )

    def decode(self, latent: torch.Tensor, *, create_graph: bool = True) -> torch.Tensor:
        q_latent = latent[..., : self.latent_dof]
        p_latent = latent[..., self.latent_dof :]
        zeros = torch.zeros(
            (*latent.shape[:-1], self.full_dof - self.latent_dof),
            dtype=latent.dtype,
            device=latent.device,
        )
        transformed = torch.cat((q_latent, zeros, p_latent, zeros), dim=-1)
        for layer in reversed(self.reflectors):
            transformed = layer.inverse(transformed)
        for layer in reversed(self.reducer):
            transformed = layer.inverse(transformed, create_graph=create_graph)
        return transformed

    def flow_step(self, latent: torch.Tensor, *, create_graph: bool = True) -> torch.Tensor:
        output = latent
        for layer in self.latent_flow:
            output = layer(output, create_graph=create_graph)
        return output

    def reconstruct(self, states_qp: torch.Tensor, *, create_graph: bool = True) -> torch.Tensor:
        return self.decode(
            self.encode(states_qp, create_graph=create_graph),
            create_graph=create_graph,
        )
