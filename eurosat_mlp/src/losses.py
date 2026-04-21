from __future__ import annotations

from typing import Iterable

import numpy as np

from .autograd import Tensor


def stable_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(shifted)
    return exp_logits / exp_logits.sum(axis=1, keepdims=True)


def softmax_cross_entropy(logits: Tensor, targets: np.ndarray) -> Tensor:
    """Mean cross-entropy loss with stable softmax for integer class labels."""
    if targets.ndim != 1:
        raise ValueError("targets must be a 1D array of class indices")

    batch_size = int(logits.data.shape[0])
    probs = stable_softmax(logits.data)

    chosen = probs[np.arange(batch_size), targets]
    loss_value = -np.log(chosen + 1e-12).mean()

    out = Tensor(loss_value, requires_grad=logits.requires_grad, children=(logits,), op="cross_entropy")

    def backward() -> None:
        if out.grad is None:
            return
        if not logits.requires_grad:
            return

        grad_logits = probs.copy()
        grad_logits[np.arange(batch_size), targets] -= 1.0
        grad_logits /= batch_size
        grad_logits *= float(out.grad)
        logits.grad += grad_logits

    out.backward_fn = backward
    return out


def l2_regularization(parameters: Iterable[Tensor]) -> Tensor:
    reg = Tensor(0.0, requires_grad=False)
    for p in parameters:
        reg = reg + (p * p).sum()
    return reg
