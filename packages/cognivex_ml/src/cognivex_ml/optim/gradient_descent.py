"""Gradient descent and numerical gradients.

Update rule: w <- w - lr * grad f(w). The gradient points uphill, so we step the other way.

* lr too small: slow progress.
* lr too large: overshoots the minimum. For f(w) = (w - 3)^2, f'' = 2, and any lr > 1 diverges
  (lr = 1 oscillates forever), because each step multiplies the error by (1 - 2 lr).

`numerical_gradient` uses central differences, (f(w + h) - f(w - h)) / 2h, which has O(h^2)
error versus O(h) for forward differences. It's used to *check* analytic gradients in tests
("gradient checking"), never for training: it costs 2 evaluations per parameter.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def numerical_gradient(
    f: Callable[[FloatArray], float], w: Sequence[float] | FloatArray, h: float = 1e-5
) -> FloatArray:
    w_arr = np.asarray(w, dtype=np.float64)
    grad = np.zeros_like(w_arr)
    for i in range(w_arr.size):
        step = np.zeros_like(w_arr)
        step.flat[i] = h
        grad.flat[i] = (f(w_arr + step) - f(w_arr - step)) / (2.0 * h)
    return grad


@dataclass
class GDResult:
    w: FloatArray
    losses: list[float] = field(default_factory=list)
    converged: bool = False
    steps: int = 0


def gradient_descent(
    loss: Callable[[FloatArray], float],
    grad: Callable[[FloatArray], FloatArray],
    w0: Sequence[float] | FloatArray,
    *,
    lr: float = 0.1,
    max_steps: int = 1_000,
    tol: float = 1e-10,
) -> GDResult:
    """Plain (full-batch) gradient descent.

    Stops when the gradient norm falls below `tol` (converged). Raises FloatingPointError
    as soon as the loss becomes non-finite, which is the classic sign of a learning rate that
    is too large.
    """
    w = np.asarray(w0, dtype=np.float64).copy()
    result = GDResult(w=w)
    for step in range(max_steps):
        current = loss(w)
        if not np.isfinite(current):
            raise FloatingPointError(f"loss diverged at step {step} (lr={lr})")
        result.losses.append(float(current))
        g = grad(w)
        if float(np.linalg.norm(g)) < tol:
            result.converged = True
            break
        w = w - lr * g
        result.steps = step + 1
    result.w = w
    return result
