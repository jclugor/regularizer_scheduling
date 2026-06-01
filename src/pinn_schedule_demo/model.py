"""Neural network model definitions."""

from __future__ import annotations

from typing import Iterable

import torch
from torch import nn


class MLP(nn.Module):
    """Small fully connected network for u_theta(x,t)."""

    def __init__(self, layers: Iterable[int], activation: str = "tanh") -> None:
        super().__init__()
        layer_sizes = list(layers)
        if len(layer_sizes) < 2:
            raise ValueError("layers must contain at least input and output dimensions")

        activation_layer = _activation(activation)
        modules: list[nn.Module] = []
        for in_dim, out_dim in zip(layer_sizes[:-2], layer_sizes[1:-1]):
            modules.append(nn.Linear(in_dim, out_dim))
            modules.append(activation_layer())
        modules.append(nn.Linear(layer_sizes[-2], layer_sizes[-1]))
        self.net = nn.Sequential(*modules)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.net:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, xt: torch.Tensor) -> torch.Tensor:
        return self.net(xt)


def build_model(config: dict) -> MLP:
    layers = config.get("layers", [2, 48, 48, 48, 1])
    activation = config.get("activation", "tanh")
    return MLP(layers=layers, activation=activation)


def _activation(name: str) -> type[nn.Module]:
    normalized = name.lower()
    if normalized == "tanh":
        return nn.Tanh
    if normalized == "relu":
        return nn.ReLU
    if normalized == "gelu":
        return nn.GELU
    if normalized == "silu":
        return nn.SiLU
    raise ValueError(f"Unsupported activation: {name}")
