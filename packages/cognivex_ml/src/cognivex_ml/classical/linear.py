"""Linear models: linear/ridge regression, logistic regression and a linear SVM.

Linear regression minimises ||Xw - y||^2. Setting the gradient 2X^T(Xw - y) to zero gives the
normal equations X^T X w = X^T y. Ridge adds lambda ||w||^2, so (X^T X + lambda I) w = X^T y.
That matrix is always invertible for lambda > 0, so ridge also fixes collinearity. We solve
with `np.linalg.solve` (an LU factorisation) instead of forming an inverse, which is faster
and more stable.

Logistic regression models P(y=1|x) = sigmoid(w.x + b) and minimises log loss. The gradient
is beautifully simple: X^T (p - y) / n. There's no closed form, so we use gradient descent.

A linear SVM minimises hinge loss max(0, 1 - y f(x)) + (lambda/2) ||w||^2. Only points inside
the margin (the support vectors) produce a gradient.
"""

import numpy as np
from numpy.typing import ArrayLike

from cognivex_ml.classical._types import FloatArray
from cognivex_ml.optim.stable import sigmoid


def _add_bias(X: FloatArray) -> FloatArray:
    return np.hstack([np.ones((X.shape[0], 1)), X])


class LinearRegression:
    def __init__(
        self, alpha: float = 0.0, method: str = "normal", lr: float = 0.01, epochs: int = 5_000
    ) -> None:
        self.alpha, self.method, self.lr, self.epochs = alpha, method, lr, epochs
        self.coef_: FloatArray = np.zeros(0)
        self.intercept_ = 0.0

    def fit(self, X: ArrayLike, y: ArrayLike) -> "LinearRegression":
        Xa, ya = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)
        Xb = _add_bias(Xa)
        penalty = self.alpha * np.eye(Xb.shape[1])
        penalty[0, 0] = 0.0  # never regularise the intercept
        if self.method == "normal":
            w = np.linalg.solve(Xb.T @ Xb + penalty, Xb.T @ ya)
        elif self.method == "gd":
            w = np.zeros(Xb.shape[1])
            n = len(ya)
            for _ in range(self.epochs):
                grad = 2 / n * (Xb.T @ (Xb @ w - ya)) + 2 / n * (penalty @ w)
                w -= self.lr * grad
        else:
            raise ValueError(f"unknown method {self.method!r}")
        self.intercept_, self.coef_ = float(w[0]), w[1:]
        return self

    def predict(self, X: ArrayLike) -> FloatArray:
        result: FloatArray = np.asarray(X, dtype=np.float64) @ self.coef_ + self.intercept_
        return result


class LogisticRegression:
    def __init__(
        self, lr: float = 0.1, epochs: int = 2_000, l2: float = 0.0, class_weight: str | None = None
    ) -> None:
        self.lr, self.epochs, self.l2, self.class_weight = lr, epochs, l2, class_weight
        self.coef_: FloatArray = np.zeros(0)
        self.intercept_ = 0.0
        self.loss_history_: list[float] = []

    def fit(self, X: ArrayLike, y: ArrayLike) -> "LogisticRegression":
        Xa, ya = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)
        n, d = Xa.shape
        w, b = np.zeros(d), 0.0
        # "balanced": weight each class by n / (2 * count), so the rare class counts as much.
        sw = np.ones(n)
        if self.class_weight == "balanced":
            pos = ya.sum()
            sw = np.where(ya == 1, n / (2 * pos), n / (2 * (n - pos)))
        for _ in range(self.epochs):
            p = sigmoid(Xa @ w + b)
            err = sw * (p - ya)
            w -= self.lr * (Xa.T @ err / n + self.l2 * w)
            b -= self.lr * err.mean()
        self.coef_, self.intercept_ = w, b
        pe = np.clip(sigmoid(Xa @ w + b), 1e-15, 1 - 1e-15)
        self.loss_history_.append(float(-np.mean(ya * np.log(pe) + (1 - ya) * np.log(1 - pe))))
        return self

    def decision_function(self, X: ArrayLike) -> FloatArray:
        result: FloatArray = np.asarray(X, dtype=np.float64) @ self.coef_ + self.intercept_
        return result

    def predict_proba(self, X: ArrayLike) -> FloatArray:
        return sigmoid(self.decision_function(X))

    def predict(self, X: ArrayLike, threshold: float = 0.5) -> FloatArray:
        return (self.predict_proba(X) >= threshold).astype(np.float64)


class LinearSVM:
    """Soft-margin linear SVM trained by (sub)gradient descent on the hinge loss."""

    def __init__(self, lam: float = 0.01, lr: float = 0.01, epochs: int = 2_000) -> None:
        self.lam, self.lr, self.epochs = lam, lr, epochs
        self.coef_: FloatArray = np.zeros(0)
        self.intercept_ = 0.0

    def fit(self, X: ArrayLike, y: ArrayLike) -> "LinearSVM":
        Xa = np.asarray(X, dtype=np.float64)
        ys = np.where(np.asarray(y) > 0, 1.0, -1.0)  # SVM labels are -1 / +1
        n, d = Xa.shape
        w, b = np.zeros(d), 0.0
        for _ in range(self.epochs):
            margins = ys * (Xa @ w + b)
            active = margins < 1  # inside the margin or misclassified
            gw = self.lam * w - (ys[active, None] * Xa[active]).sum(axis=0) / n
            gb = -ys[active].sum() / n
            w -= self.lr * gw
            b -= self.lr * gb
        self.coef_, self.intercept_ = w, b
        return self

    def decision_function(self, X: ArrayLike) -> FloatArray:
        result: FloatArray = np.asarray(X, dtype=np.float64) @ self.coef_ + self.intercept_
        return result

    def predict(self, X: ArrayLike) -> FloatArray:
        return (self.decision_function(X) >= 0).astype(np.float64)
