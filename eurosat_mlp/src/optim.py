from __future__ import annotations

import math
from typing import Iterable

import numpy as np

from .autograd import Tensor


class SGD:
    def __init__(self, parameters: Iterable[Tensor], lr: float, max_grad_norm: float = 5.0) -> None:
        self.parameters: list[Tensor] = list(parameters)
        self.lr = float(lr)
        self.max_grad_norm = float(max_grad_norm)

    def iter_grads(self):
        for p in self.parameters:
            if p.grad is not None:
                yield p, p.grad

    def global_grad_norm(self) -> float:
        total = 0.0
        for param, grad in self.iter_grads():
            if not np.all(np.isfinite(grad)):
                return math.inf
            total += float(np.sum(grad * grad))
        return float(np.sqrt(total))

    def clip_grad_norm(self) -> float:
        norm = self.global_grad_norm()
        if not np.isfinite(norm):
            raise FloatingPointError("non-finite gradient detected")
        if norm > self.max_grad_norm and norm > 0:
            scale = self.max_grad_norm / norm
            for param, grad in self.iter_grads():
                grad *= scale
        return norm

    def step(self) -> None:
        self.clip_grad_norm()
        for p, grad in self.iter_grads():
            if not np.all(np.isfinite(grad)):
                raise FloatingPointError("non-finite gradient detected")
            p.data -= self.lr * grad

    def zero_grad(self) -> None:
        for p in self.parameters:
            p.zero_grad()

    def set_lr(self, new_lr: float) -> None:
        self.lr = float(new_lr)
