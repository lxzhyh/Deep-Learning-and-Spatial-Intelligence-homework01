from __future__ import annotations

from typing import Callable, Sequence

import numpy as np


ArrayLike = np.ndarray | float | int
Shape = tuple[int, ...]


def to_numpy(data: ArrayLike) -> np.ndarray:
    if isinstance(data, np.ndarray):
        return data.astype(np.float32, copy=False)
    return np.array(data, dtype=np.float32)


def sum_to_shape(grad: np.ndarray, target_shape: Shape) -> np.ndarray:
    """Reduce a broadcasted gradient back to the original tensor shape."""
    if grad.shape == target_shape:
        return grad

    while len(target_shape) < grad.ndim:
        grad = grad.sum(axis=0)

    for axis, size in enumerate(target_shape):
        if size == 1:
            grad = grad.sum(axis=axis, keepdims=True)

    return grad.reshape(target_shape)


def as_tensor(value: ArrayLike | "Tensor") -> "Tensor":
    return value if isinstance(value, Tensor) else Tensor(value)


class Tensor:
    def __init__(
        self,
        data: ArrayLike,
        requires_grad: bool = False,
        children: Sequence["Tensor"] = (),
        op: str = "",
    ) -> None:
        self.data = to_numpy(data)
        self.requires_grad = requires_grad
        self.grad: np.ndarray | None = np.zeros_like(self.data, dtype=np.float32) if requires_grad else None
        self.parents = set(children)
        self.op = op
        self.backward_fn: Callable[[], None] = lambda: None

    @property
    def shape(self) -> Shape:
        return self.data.shape

    def __repr__(self) -> str:
        return f"Tensor(shape={self.data.shape}, requires_grad={self.requires_grad})"

    def zero_grad(self) -> None:
        if self.requires_grad:
            self.grad = np.zeros_like(self.data, dtype=np.float32)

    def __add__(self, other: ArrayLike | "Tensor") -> "Tensor":
        other_t = as_tensor(other)
        out = Tensor(
            self.data + other_t.data,
            requires_grad=self.requires_grad or other_t.requires_grad,
            children=(self, other_t),
            op="add",
        )

        def backward_fn() -> None:
            if out.grad is None:
                return
            if self.requires_grad:
                self.grad += sum_to_shape(out.grad, self.shape)
            if other_t.requires_grad:
                other_t.grad += sum_to_shape(out.grad, other_t.shape)

        out.backward_fn = backward_fn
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
        other_t = as_tensor(other)
        out = Tensor(
            self.data * other_t.data,
            requires_grad=self.requires_grad or other_t.requires_grad,
            children=(self, other_t),
            op="mul",
        )

        def backward_fn() -> None:
            if out.grad is None:
                return
            if self.requires_grad:
                self.grad += sum_to_shape(out.grad * other_t.data, self.shape)
            if other_t.requires_grad:
                other_t.grad += sum_to_shape(out.grad * self.data, other_t.shape)

        out.backward_fn = backward_fn
        return out

    def __rmul__(self, other: ArrayLike | "Tensor") -> "Tensor":
        return self * other

    def __truediv__(self, other: ArrayLike | "Tensor") -> "Tensor":
        other_t = as_tensor(other)
        return self * (other_t ** -1.0)

    def __pow__(self, power: float) -> "Tensor":
        out = Tensor(
            self.data ** power,
            requires_grad=self.requires_grad,
            children=(self,),
            op="pow",
        )

        def backward_fn() -> None:
            if out.grad is None:
                return
            if self.requires_grad:
                self.grad += out.grad * (power * (self.data ** (power - 1)))

        out.backward_fn = backward_fn
        return out

    def __matmul__(self, other: "Tensor") -> "Tensor":
        if not isinstance(other, Tensor):
            raise TypeError("matmul requires a Tensor on the right-hand side")

        out = Tensor(
            self.data @ other.data,
            requires_grad=self.requires_grad or other.requires_grad,
            children=(self, other),
            op="matmul",
        )

        def backward_fn() -> None:
            if out.grad is None:
                return
            if self.requires_grad:
                self.grad += out.grad @ other.data.T
            if other.requires_grad:
                other.grad += self.data.T @ out.grad

        out.backward_fn = backward_fn
        return out

    def sum(self, axis: int | Shape | None = None, keepdims: bool = False) -> "Tensor":
        out = Tensor(
            self.data.sum(axis=axis, keepdims=keepdims),
            requires_grad=self.requires_grad,
            children=(self,),
            op="sum",
        )

        def backward_fn() -> None:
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

        out.backward_fn = backward_fn
        return out

    def mean(self, axis: int | Shape | None = None, keepdims: bool = False) -> "Tensor":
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
            children=(self,),
            op="relu",
        )

        def backward_fn() -> None:
            if out.grad is None:
                return
            if self.requires_grad:
                self.grad += out.grad * (self.data > 0)

        out.backward_fn = backward_fn
        return out

    def sigmoid(self) -> "Tensor":
        sig = 1.0 / (1.0 + np.exp(-self.data))
        out = Tensor(
            sig,
            requires_grad=self.requires_grad,
            children=(self,),
            op="sigmoid",
        )

        def backward_fn() -> None:
            if out.grad is None:
                return
            if self.requires_grad:
                self.grad += out.grad * sig * (1.0 - sig)

        out.backward_fn = backward_fn
        return out

    def tanh(self) -> "Tensor":
        t = np.tanh(self.data)
        out = Tensor(
            t,
            requires_grad=self.requires_grad,
            children=(self,),
            op="tanh",
        )

        def backward_fn() -> None:
            if out.grad is None:
                return
            if self.requires_grad:
                self.grad += out.grad * (1.0 - (t ** 2))

        out.backward_fn = backward_fn
        return out

    def backward(self, grad: np.ndarray | None = None) -> None:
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
            for parent in node.parents:
                build(parent)
            topo.append(node)

        build(self)

        self.grad = grad.astype(np.float32, copy=False)
        for node in reversed(topo):
            node.backward_fn()


def tensor(data: ArrayLike, requires_grad: bool = False) -> Tensor:
    return Tensor(data, requires_grad=requires_grad)
