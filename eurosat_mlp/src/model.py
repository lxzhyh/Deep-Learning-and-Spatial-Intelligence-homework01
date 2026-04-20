from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence

import numpy as np

from .autograd import Tensor


@dataclass
class Linear:
    in_features: int
    out_features: int

    def __post_init__(self) -> None:
        scale = np.sqrt(2.0 / self.in_features)
        self.weight = Tensor(np.random.randn(self.in_features, self.out_features) * scale, requires_grad=True)
        self.bias = Tensor(np.zeros((1, self.out_features), dtype=np.float32), requires_grad=True)

    def __call__(self, x: Tensor) -> Tensor:
        return x @ self.weight + self.bias

    def parameters(self) -> List[Tensor]:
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
        self.fc1 = Linear(input_dim, h1)
        self.fc2 = Linear(h1, h2)
        self.fc3 = Linear(h2, num_classes)

    def _activate(self, x: Tensor) -> Tensor:
        if self.activation == "relu":
            return x.relu()
        if self.activation == "sigmoid":
            return x.sigmoid()
        return x.tanh()

    def forward(self, x: Tensor) -> Tensor:
        x = self._activate(self.fc1(x))
        x = self._activate(self.fc2(x))
        logits = self.fc3(x)
        return logits

    def __call__(self, x: Tensor) -> Tensor:
        return self.forward(x)

    def parameters(self) -> List[Tensor]:
        params: List[Tensor] = []
        params.extend(self.fc1.parameters())
        params.extend(self.fc2.parameters())
        params.extend(self.fc3.parameters())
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
