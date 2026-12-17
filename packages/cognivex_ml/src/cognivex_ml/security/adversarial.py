"""Adversarial examples on a logistic-regression model, with exact input gradients.

For p = sigmoid(w.x + b) and cross-entropy loss L, dL/dx = (p - y) w. An attacker who may
change each feature by at most eps (an L-infinity ball) maximises the loss:

* FGSM (Goodfellow et al., 2015): one step x' = x + eps * sign(dL/dx). For a LINEAR model this
  is exactly optimal: the loss rises by eps * ||w||_1, which grows with dimension. That is why
  high-dimensional inputs (images) are so fragile: many tiny changes add up.
* PGD (Madry et al., 2018): repeat small signed steps and project back into the eps-ball;
  the standard strong first-order attack for non-linear models.
* Adversarial training: fit on attacked examples (min over weights of max over perturbations).
"""

import numpy as np

FloatArray = np.ndarray[tuple[int, ...], np.dtype[np.float64]]


def _sigmoid(z: FloatArray) -> FloatArray:
    out: FloatArray = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
    return out


def fit_logistic(
    X: FloatArray,
    y: FloatArray,
    l2: float = 1e-3,
    lr: float = 0.5,
    epochs: int = 300,
    adversarial_eps: float = 0.0,
) -> tuple[FloatArray, float]:
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(epochs):
        Xt = fgsm(X, y, w, b, adversarial_eps) if adversarial_eps > 0 else X
        g = _sigmoid(Xt @ w + b) - y
        w -= lr * (Xt.T @ g / len(y) + l2 * w)
        b -= lr * float(g.mean())
    return w, b


def input_gradient(X: FloatArray, y: FloatArray, w: FloatArray, b: float) -> FloatArray:
    grad: FloatArray = (_sigmoid(X @ w + b) - y)[:, None] * w[None, :]
    return grad


def fgsm(X: FloatArray, y: FloatArray, w: FloatArray, b: float, eps: float) -> FloatArray:
    out: FloatArray = X + eps * np.sign(input_gradient(X, y, w, b))
    return out


def pgd(
    X: FloatArray,
    y: FloatArray,
    w: FloatArray,
    b: float,
    eps: float,
    steps: int = 10,
    step_size: float | None = None,
    rng: np.random.Generator | None = None,
) -> FloatArray:
    alpha = step_size or 2.5 * eps / steps
    Xa = X + (rng.uniform(-eps, eps, X.shape) if rng is not None else 0.0)  # random start
    for _ in range(steps):
        Xa = Xa + alpha * np.sign(input_gradient(Xa, y, w, b))
        Xa = X + np.clip(Xa - X, -eps, eps)  # project back into the L-inf ball
    return Xa


def accuracy(X: FloatArray, y: FloatArray, w: FloatArray, b: float) -> float:
    return float(np.mean((X @ w + b > 0) == (y == 1)))
