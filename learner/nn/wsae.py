"""弱辛自编码器。训练时用解码器的雅可比矩阵计算辛约束罚项。"""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import nn

from .layers import make_mlp


class WeaklySymplecticAutoencoder(nn.Module):
    """MLP autoencoder regularized by the decoder pullback symplectic form."""

    def __init__(
        self,
        full_dimension: int,
        latent_dimension: int,
        hidden_layers: Iterable[int],
        activation: str,
    ) -> None:
        super().__init__()
        if full_dimension % 2 or latent_dimension % 2:
            raise ValueError("full_dimension and latent_dimension must be even")
        if not 0 < latent_dimension < full_dimension:
            raise ValueError("latent_dimension must be positive and smaller than full_dimension")
        self.full_dimension = int(full_dimension)
        self.latent_dimension = int(latent_dimension)
        self.hidden_layers = tuple(int(value) for value in hidden_layers)
        self.activation = activation
        self.encoder_network = make_mlp(
            (self.full_dimension, *self.hidden_layers, self.latent_dimension), activation
        )
        self.decoder_network = make_mlp(
            (self.latent_dimension, *reversed(self.hidden_layers), self.full_dimension), activation
        )
        self.register_buffer("shift", torch.zeros(self.full_dimension))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def encode(self, states: torch.Tensor) -> torch.Tensor:
        return self.encoder_network(states - self.shift)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return self.decoder_network(latent) + self.shift

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(states))
