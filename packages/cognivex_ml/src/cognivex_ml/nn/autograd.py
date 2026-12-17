"""A small reverse-mode automatic differentiation engine over NumPy arrays.

Every operation records its inputs and a `_backward` closure that applies the **chain rule**:
given dL/d(output), it adds dL/d(input) into each input's `.grad`. `backward()` visits nodes in
reverse topological order, so every gradient is complete before it's propagated further.

Broadcasting: if `a` (shape (3,)) was broadcast to (4, 3) in the forward pass, its gradient
must be **summed** back over the broadcast axes. `_unbroadcast` does that. Forgetting it is the
classic autograd bug.

This is how PyTorch works conceptually. PyTorch adds C++/CUDA kernels, in-place op tracking and
many more ops.
"""

from collections.abc import Callable
from typing import Any, Union

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]
Operand = Union["Tensor", float, int, ArrayLike]


def _unbroadcast(grad: Array, shape: tuple[int, ...]) -> Array:
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


class Tensor:
    def __init__(
        self,
        data: ArrayLike,
        requires_grad: bool = False,
        _parents: tuple["Tensor", ...] = (),
        _op: str = "",
    ) -> None:
        self.data: Array = np.asarray(data, dtype=np.float64)
        self.requires_grad = requires_grad
        self.grad: Array | None = None
        self._parents = _parents
        self._backward: Callable[[], None] = lambda: None
        self._op = _op

    # ------------------------------------------------------------------ basics
    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    def __repr__(self) -> str:
        return f"Tensor(shape={self.shape}, op={self._op or 'leaf'})"

    def _accumulate(self, g: Array) -> None:
        if not self.requires_grad:
            return
        g = _unbroadcast(g, self.shape)
        self.grad = g.copy() if self.grad is None else self.grad + g

    @staticmethod
    def _lift(x: Operand) -> "Tensor":
        return x if isinstance(x, Tensor) else Tensor(x)

    def _make(self, data: Array, parents: tuple["Tensor", ...], op: str) -> "Tensor":
        return Tensor(data, any(p.requires_grad for p in parents), parents, op)

    def backward(self, grad: ArrayLike | None = None) -> None:
        topo: list[Tensor] = []
        seen: set[int] = set()

        def visit(t: Tensor) -> None:  # iterative DFS would avoid recursion limits on huge graphs
            if id(t) in seen:
                return
            seen.add(id(t))
            for p in t._parents:
                visit(p)
            topo.append(t)

        visit(self)
        self.grad = np.ones_like(self.data) if grad is None else np.asarray(grad, dtype=np.float64)
        for t in reversed(topo):
            t._backward()

    def zero_grad(self) -> None:
        self.grad = None

    # ------------------------------------------------------------------ arithmetic
    def __add__(self, other: Operand) -> "Tensor":
        o = self._lift(other)
        out = self._make(self.data + o.data, (self, o), "add")

        def _bw() -> None:
            if out.grad is None:  # branch didn't reach the loss / needs no grad
                return
            self._accumulate(out.grad)
            o._accumulate(out.grad)

        out._backward = _bw
        return out

    __radd__ = __add__

    def __mul__(self, other: Operand) -> "Tensor":
        o = self._lift(other)
        out = self._make(self.data * o.data, (self, o), "mul")

        def _bw() -> None:
            if out.grad is None:  # branch didn't reach the loss / needs no grad
                return
            self._accumulate(out.grad * o.data)  # d(ab)/da = b
            o._accumulate(out.grad * self.data)

        out._backward = _bw
        return out

    __rmul__ = __mul__

    def __neg__(self) -> "Tensor":
        return self * -1.0

    def __sub__(self, other: Operand) -> "Tensor":
        return self + (-self._lift(other))

    def __rsub__(self, other: Operand) -> "Tensor":
        return self._lift(other) - self

    def __truediv__(self, other: Operand) -> "Tensor":
        return self * self._lift(other) ** -1.0

    def __rtruediv__(self, other: Operand) -> "Tensor":
        return self._lift(other) * self**-1.0

    def __pow__(self, k: float) -> "Tensor":
        out = self._make(self.data**k, (self,), f"pow{k}")

        def _bw() -> None:
            if out.grad is None:  # branch didn't reach the loss / needs no grad
                return
            self._accumulate(out.grad * k * self.data ** (k - 1))

        out._backward = _bw
        return out

    def __matmul__(self, other: "Tensor") -> "Tensor":
        out = self._make(self.data @ other.data, (self, other), "matmul")

        def _bw() -> None:
            if out.grad is None:  # branch didn't reach the loss / needs no grad
                return
            # Y = A B  =>  dA = dY B^T,  dB = A^T dY   (shapes make this unambiguous)
            self._accumulate(out.grad @ np.swapaxes(other.data, -1, -2))
            other._accumulate(np.swapaxes(self.data, -1, -2) @ out.grad)

        out._backward = _bw
        return out

    # ------------------------------------------------------------------ elementwise
    def exp(self) -> "Tensor":
        e = np.exp(self.data)
        out = self._make(e, (self,), "exp")

        def _bw() -> None:
            if out.grad is None:  # branch didn't reach the loss / needs no grad
                return
            self._accumulate(out.grad * e)

        out._backward = _bw
        return out

    def log(self) -> "Tensor":
        out = self._make(np.log(self.data), (self,), "log")

        def _bw() -> None:
            if out.grad is None:  # branch didn't reach the loss / needs no grad
                return
            self._accumulate(out.grad / self.data)

        out._backward = _bw
        return out

    def relu(self) -> "Tensor":
        out = self._make(np.maximum(self.data, 0.0), (self,), "relu")

        def _bw() -> None:
            if out.grad is None:  # branch didn't reach the loss / needs no grad
                return
            self._accumulate(out.grad * (self.data > 0))

        out._backward = _bw
        return out

    def tanh(self) -> "Tensor":
        t = np.tanh(self.data)
        out = self._make(t, (self,), "tanh")

        def _bw() -> None:
            if out.grad is None:  # branch didn't reach the loss / needs no grad
                return
            self._accumulate(out.grad * (1 - t**2))

        out._backward = _bw
        return out

    def sigmoid(self) -> "Tensor":
        s = np.where(
            self.data >= 0,
            1 / (1 + np.exp(-np.abs(self.data))),
            np.exp(-np.abs(self.data)) / (1 + np.exp(-np.abs(self.data))),
        )
        out = self._make(s, (self,), "sigmoid")

        def _bw() -> None:
            if out.grad is None:  # branch didn't reach the loss / needs no grad
                return
            self._accumulate(out.grad * s * (1 - s))

        out._backward = _bw
        return out

    # ------------------------------------------------------------------ reductions / shape
    def sum(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> "Tensor":
        total = np.asarray(self.data.sum(axis=axis, keepdims=True), dtype=np.float64)
        if not keepdims:
            total = total.squeeze(axis) if axis is not None else total.reshape(())
        out = self._make(total, (self,), "sum")

        def _bw() -> None:
            if out.grad is None:  # branch didn't reach the loss / needs no grad
                return
            g = out.grad
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            self._accumulate(np.broadcast_to(g, self.shape).copy())

        out._backward = _bw
        return out

    def mean(self, axis: int | None = None, keepdims: bool = False) -> "Tensor":
        n = self.data.size if axis is None else self.data.shape[axis]
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / n)

    def max(self, axis: int, keepdims: bool = False) -> "Tensor":
        m = self.data.max(axis=axis, keepdims=True)
        out = self._make(m if keepdims else np.squeeze(m, axis), (self,), "max")

        def _bw() -> None:
            if out.grad is None:  # branch didn't reach the loss / needs no grad
                return
            g = out.grad if keepdims else np.expand_dims(out.grad, axis)
            mask = self.data == m
            mask = mask / mask.sum(axis=axis, keepdims=True)  # split ties evenly
            self._accumulate(mask * g)

        out._backward = _bw
        return out

    def reshape(self, *shape: int) -> "Tensor":
        out = self._make(self.data.reshape(shape), (self,), "reshape")

        def _bw() -> None:
            if out.grad is None:  # branch didn't reach the loss / needs no grad
                return
            self._accumulate(out.grad.reshape(self.shape))

        out._backward = _bw
        return out

    def transpose(self, *axes: int) -> "Tensor":
        out = self._make(self.data.transpose(axes), (self,), "transpose")

        def _bw() -> None:
            if out.grad is None:  # branch didn't reach the loss / needs no grad
                return
            self._accumulate(out.grad.transpose(np.argsort(axes)))

        out._backward = _bw
        return out

    def __getitem__(self, idx: Any) -> "Tensor":
        out = self._make(np.asarray(self.data[idx]), (self,), "getitem")

        def _bw() -> None:
            if out.grad is None:  # branch didn't reach the loss / needs no grad
                return
            g = np.zeros_like(self.data)
            np.add.at(g, idx, out.grad)
            self._accumulate(g)

        out._backward = _bw
        return out

    # ------------------------------------------------------------------ composite
    def log_softmax(self, axis: int = -1) -> "Tensor":
        shifted = self - Tensor(self.data.max(axis=axis, keepdims=True))  # stability constant
        return shifted - shifted.exp().sum(axis=axis, keepdims=True).log()

    def softmax(self, axis: int = -1) -> "Tensor":
        return self.log_softmax(axis).exp()


def concat(tensors: list[Tensor], axis: int = -1) -> Tensor:
    data = np.concatenate([t.data for t in tensors], axis=axis)
    out = Tensor(data, any(t.requires_grad for t in tensors), tuple(tensors), "concat")
    sizes = np.cumsum([t.shape[axis] for t in tensors])[:-1]

    def _bw() -> None:
        if out.grad is None:  # branch didn't reach the loss / needs no grad
            return
        for t, g in zip(tensors, np.split(out.grad, sizes, axis=axis), strict=True):
            t._accumulate(g)

    out._backward = _bw
    return out
