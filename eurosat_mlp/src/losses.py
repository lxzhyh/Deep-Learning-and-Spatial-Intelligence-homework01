from __future__ import annotations

from typing import Iterable

import numpy as np

from .autograd import Tensor


def softmax_cross_entropy(logits: Tensor, targets: np.ndarray) -> Tensor:
    """Mean cross-entropy loss with stable softmax for integer class labels."""
    if targets.ndim != 1:
        raise ValueError("targets must be a 1D array of class indices")

    batch_size = logits.data.shape[0]
    shifted = logits.data - logits.data.max(axis=1, keepdims=True)
    exp_logits = np.exp(shifted)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

    chosen = probs[np.arange(batch_size), targets]
    loss_value = -np.log(chosen + 1e-12).mean()

    out = Tensor(loss_value, requires_grad=logits.requires_grad, _children=(logits,), _op="cross_entropy")

    def _backward() -> None:
        if out.grad is None:
            return
        if not logits.requires_grad:
            return

        grad_logits = probs.copy()
        grad_logits[np.arange(batch_size), targets] -= 1.0
        grad_logits /= batch_size
        grad_logits *= float(out.grad)
        logits.grad += grad_logits

    out._backward = _backward
    return out


def l2_regularization(parameters: Iterable[Tensor]) -> Tensor:
    reg = Tensor(0.0)
    for p in parameters:
        reg = reg + (p * p).sum()
    return reg
