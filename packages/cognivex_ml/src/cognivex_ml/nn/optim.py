"""Optimisers.

* **SGD:** w -= lr * g
* **Momentum:** v = beta v + g; w -= lr v. This is a velocity that smooths noisy gradients and
  speeds travel along consistent directions.
* **Adam:** per-parameter step sizes from running estimates of the gradient's first moment
  (m) and second moment (v), with bias correction because both start at 0:
      m = b1 m + (1-b1) g;  v = b2 v + (1-b2) g^2
      w -= lr * m_hat / (sqrt(v_hat) + eps)
* **Weight decay** (AdamW style) shrinks weights directly: w -= lr * wd * w, which is L2
  regularisation decoupled from the adaptive scaling.
"""

from collections.abc import Iterable

import numpy as np

from cognivex_ml.nn.autograd import Tensor


class SGD:
    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 0.01,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
    ) -> None:
        self.params = list(params)
        self.lr, self.momentum, self.wd = lr, momentum, weight_decay
        self.v = [np.zeros_like(p.data) for p in self.params]

    def step(self) -> None:
        for p, v in zip(self.params, self.v, strict=True):
            if p.grad is None:
                continue
            g = p.grad + self.wd * p.data
            v *= self.momentum
            v += g
            p.data -= self.lr * v

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()


class Adam:
    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        self.params = list(params)
        self.lr, (self.b1, self.b2), self.eps, self.wd = lr, betas, eps, weight_decay
        self.m = [np.zeros_like(p.data) for p in self.params]
        self.v = [np.zeros_like(p.data) for p in self.params]
        self.t = 0

    def step(self) -> None:
        self.t += 1
        for p, m, v in zip(self.params, self.m, self.v, strict=True):
            if p.grad is None:
                continue
            g = p.grad
            m *= self.b1
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * g**2
            m_hat = m / (1 - self.b1**self.t)
            v_hat = v / (1 - self.b2**self.t)
            p.data -= self.lr * (m_hat / (np.sqrt(v_hat) + self.eps) + self.wd * p.data)

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()
