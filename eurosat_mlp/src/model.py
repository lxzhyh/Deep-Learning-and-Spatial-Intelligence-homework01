from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .autograd import Tensor


def resolve_init_scale(init: str, in_features: int) -> float:
    key = init.lower()
    if key in {"he", "kaiming"}:
        return float(np.sqrt(2.0 / in_features))
    if key in {"xavier", "glorot"}:
        return float(np.sqrt(1.0 / in_features))
    raise ValueError("init must be one of: he/kaiming, xavier/glorot")


@dataclass
class Linear:
    in_features: int
    out_features: int
    init: str = "xavier"

    def __post_init__(self) -> None:
        scale = resolve_init_scale(self.init, self.in_features)
        self.weight = Tensor(np.random.randn(self.in_features, self.out_features) * scale, requires_grad=True)
        self.bias = Tensor(np.zeros((1, self.out_features), dtype=np.float32), requires_grad=True)

    def __call__(self, x: Tensor) -> Tensor:
        return x @ self.weight + self.bias

    def parameters(self) -> list[Tensor]:
        return [self.weight, self.bias]


class MLP3Layer:
    """Three-layer MLP: input -> hidden1 -> hidden2 -> output."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int],
        num_classes: int,
        activation: str = "relu",
    ) -> None:
        if len(hidden_dims) != 2:
            raise ValueError("hidden_dims must contain exactly two values, e.g. [512, 256]")

        self.activation = activation.lower()
        if self.activation not in {"relu", "sigmoid", "tanh"}:
            raise ValueError("activation must be one of: relu, sigmoid, tanh")

        h1, h2 = hidden_dims
        hidden_init = "he" if self.activation == "relu" else "xavier"
        self.fc1 = Linear(input_dim, h1, init=hidden_init)
        self.fc2 = Linear(h1, h2, init=hidden_init)
        self.fc3 = Linear(h2, num_classes, init="xavier")

    def activate(self, x: Tensor) -> Tensor:
        if self.activation == "relu":
            return x.relu()
        if self.activation == "sigmoid":
            return x.sigmoid()
        return x.tanh()

    def forward(self, x: Tensor) -> Tensor:
        x = self.activate(self.fc1(x))
        x = self.activate(self.fc2(x))
        logits = self.fc3(x)
        return logits

    def __call__(self, x: Tensor) -> Tensor:
        return self.forward(x)

    def parameters(self) -> list[Tensor]:
        params: list[Tensor] = []
        for layer in (self.fc1, self.fc2, self.fc3):
            params.extend(layer.parameters())
        return params

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad()

    def state_dict(self) -> dict[str, np.ndarray]:
        return {
            "fc1_weight": self.fc1.weight.data.copy(),
            "fc1_bias": self.fc1.bias.data.copy(),
            "fc2_weight": self.fc2.weight.data.copy(),
            "fc2_bias": self.fc2.bias.data.copy(),
            "fc3_weight": self.fc3.weight.data.copy(),
            "fc3_bias": self.fc3.bias.data.copy(),
        }

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        self.fc1.weight.data[...] = state["fc1_weight"]
        self.fc1.bias.data[...] = state["fc1_bias"]
        self.fc2.weight.data[...] = state["fc2_weight"]
        self.fc2.bias.data[...] = state["fc2_bias"]
        self.fc3.weight.data[...] = state["fc3_weight"]
        self.fc3.bias.data[...] = state["fc3_bias"]
