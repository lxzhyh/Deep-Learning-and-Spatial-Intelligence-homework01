from __future__ import annotations

from typing import Iterable, List

from .autograd import Tensor


class SGD:
    def __init__(self, parameters: Iterable[Tensor], lr: float) -> None:
        self.parameters: List[Tensor] = list(parameters)
        self.lr = float(lr)

    def step(self) -> None:
        for p in self.parameters:
            if p.grad is None:
                continue
            p.data -= self.lr * p.grad

    def zero_grad(self) -> None:
        for p in self.parameters:
            p.zero_grad()

    def set_lr(self, new_lr: float) -> None:
        self.lr = float(new_lr)
