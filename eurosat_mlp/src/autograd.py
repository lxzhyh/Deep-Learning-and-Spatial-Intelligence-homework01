from __future__ import annotations

from typing import Callable, Iterable, Optional, Sequence, Tuple

import numpy as np


ArrayLike = np.ndarray | float | int


def _to_numpy(data: ArrayLike) -> np.ndarray:
    if isinstance(data, np.ndarray):
        return data.astype(np.float32, copy=False)
    return np.array(data, dtype=np.float32)


def _sum_to_shape(grad: np.ndarray, target_shape: Tuple[int, ...]) -> np.ndarray:
    """Reduce a broadcasted gradient back to the original tensor shape."""
    if grad.shape == target_shape:
        return grad

    while len(target_shape) < grad.ndim:
        grad = grad.sum(axis=0)

    for axis, size in enumerate(target_shape):
        if size == 1:
            grad = grad.sum(axis=axis, keepdims=True)

    return grad.reshape(target_shape)


class Tensor:
    def __init__(
        self,
        data: ArrayLike,
        requires_grad: bool = False,
        _children: Sequence["Tensor"] = (),
        _op: str = "",
    ) -> None:
        self.data = _to_numpy(data)
        self.requires_grad = requires_grad
        self.grad: Optional[np.ndarray] = np.zeros_like(self.data, dtype=np.float32) if requires_grad else None
        self._prev = set(_children)
        self._op = _op
        self._backward: Callable[[], None] = lambda: None

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.data.shape

    def __repr__(self) -> str:
        return f"Tensor(shape={self.data.shape}, requires_grad={self.requires_grad})"

    def zero_grad(self) -> None:
        if self.requires_grad:
            self.grad = np.zeros_like(self.data, dtype=np.float32)

    def __add__(self, other: ArrayLike | "Tensor") -> "Tensor":
        other_t = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(
            self.data + other_t.data,
            requires_grad=self.requires_grad or other_t.requires_grad,
            _children=(self, other_t),
            _op="add",
        )

        def _backward() -> None:
            if out.grad is None:
                return
            if self.requires_grad:
                self.grad += _sum_to_shape(out.grad, self.shape)
            if other_t.requires_grad:
                other_t.grad += _sum_to_shape(out.grad, other_t.shape)

        out._backward = _backward
        return out

    def __radd__(self, other: ArrayLike | "Tensor") -> "Tensor":
        return self + other

    def __sub__(self, other: ArrayLike | "Tensor") -> "Tensor":
        return self + (-other)

    def __rsub__(self, other: ArrayLike | "Tensor") -> "Tensor":
        return other + (-self)

    def __neg__(self) -> "Tensor":
        return self * -1.0

    def __mul__(self, other: ArrayLike | "Tensor") -> "Tensor":
        other_t = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(
            self.data * other_t.data,
            requires_grad=self.requires_grad or other_t.requires_grad,
            _children=(self, other_t),
            _op="mul",
        )

        def _backward() -> None:
            if out.grad is None:
                return
            if self.requires_grad:
                self.grad += _sum_to_shape(out.grad * other_t.data, self.shape)
            if other_t.requires_grad:
                other_t.grad += _sum_to_shape(out.grad * self.data, other_t.shape)

        out._backward = _backward
        return out

    def __rmul__(self, other: ArrayLike | "Tensor") -> "Tensor":
        return self * other

    def __truediv__(self, other: ArrayLike | "Tensor") -> "Tensor":
        other_t = other if isinstance(other, Tensor) else Tensor(other)
        return self * (other_t ** -1.0)

    def __pow__(self, power: float) -> "Tensor":
        out = Tensor(
            self.data ** power,
            requires_grad=self.requires_grad,
            _children=(self,),
            _op="pow",
        )

        def _backward() -> None:
            if out.grad is None:
                return
            if self.requires_grad:
                self.grad += out.grad * (power * (self.data ** (power - 1)))

        out._backward = _backward
        return out

    def __matmul__(self, other: "Tensor") -> "Tensor":
        if not isinstance(other, Tensor):
            raise TypeError("matmul requires a Tensor on the right-hand side")

        out = Tensor(
            self.data @ other.data,
            requires_grad=self.requires_grad or other.requires_grad,
            _children=(self, other),
            _op="matmul",
        )

        def _backward() -> None:
            if out.grad is None:
                return
            if self.requires_grad:
                self.grad += out.grad @ other.data.T
            if other.requires_grad:
                other.grad += self.data.T @ out.grad

        out._backward = _backward
        return out

    def sum(self, axis: Optional[int | Tuple[int, ...]] = None, keepdims: bool = False) -> "Tensor":
        out = Tensor(
            self.data.sum(axis=axis, keepdims=keepdims),
            requires_grad=self.requires_grad,
            _children=(self,),
            _op="sum",
        )

        def _backward() -> None:
            if out.grad is None:
                return
            if not self.requires_grad:
                return

            grad = out.grad
            if axis is None:
                self.grad += np.ones_like(self.data, dtype=np.float32) * grad
                return

            axes = axis if isinstance(axis, tuple) else (axis,)
            normalized_axes = tuple(ax if ax >= 0 else ax + self.data.ndim for ax in axes)
            if not keepdims:
                for ax in sorted(normalized_axes):
                    grad = np.expand_dims(grad, axis=ax)
            self.grad += np.broadcast_to(grad, self.data.shape)

        out._backward = _backward
        return out

    def mean(self, axis: Optional[int | Tuple[int, ...]] = None, keepdims: bool = False) -> "Tensor":
        if axis is None:
            denom = float(self.data.size)
        else:
            axes = axis if isinstance(axis, tuple) else (axis,)
            denom = 1.0
            for ax in axes:
                denom *= self.data.shape[ax]
        return self.sum(axis=axis, keepdims=keepdims) / denom

    def relu(self) -> "Tensor":
        out = Tensor(
            np.maximum(0.0, self.data),
            requires_grad=self.requires_grad,
            _children=(self,),
            _op="relu",
        )

        def _backward() -> None:
            if out.grad is None:
                return
            if self.requires_grad:
                self.grad += out.grad * (self.data > 0)

        out._backward = _backward
        return out

    def sigmoid(self) -> "Tensor":
        sig = 1.0 / (1.0 + np.exp(-self.data))
        out = Tensor(
            sig,
            requires_grad=self.requires_grad,
            _children=(self,),
            _op="sigmoid",
        )

        def _backward() -> None:
            if out.grad is None:
                return
            if self.requires_grad:
                self.grad += out.grad * sig * (1.0 - sig)

        out._backward = _backward
        return out

    def tanh(self) -> "Tensor":
        t = np.tanh(self.data)
        out = Tensor(
            t,
            requires_grad=self.requires_grad,
            _children=(self,),
            _op="tanh",
        )

        def _backward() -> None:
            if out.grad is None:
                return
            if self.requires_grad:
                self.grad += out.grad * (1.0 - (t ** 2))

        out._backward = _backward
        return out

    def backward(self, grad: Optional[np.ndarray] = None) -> None:
        if grad is None:
            if self.data.size != 1:
                raise RuntimeError("grad must be specified for non-scalar tensors")
            grad = np.ones_like(self.data, dtype=np.float32)

        topo: list[Tensor] = []
        visited: set[Tensor] = set()

        def build(node: Tensor) -> None:
            if node in visited:
                return
            visited.add(node)
            for parent in node._prev:
                build(parent)
            topo.append(node)

        build(self)

        self.grad = grad.astype(np.float32, copy=False)
        for node in reversed(topo):
            node._backward()


def tensor(data: ArrayLike, requires_grad: bool = False) -> Tensor:
    return Tensor(data, requires_grad=requires_grad)
