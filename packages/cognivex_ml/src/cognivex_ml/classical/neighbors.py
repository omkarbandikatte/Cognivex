"""K-nearest neighbours and Gaussian Naive Bayes.

KNN stores the training set and predicts by majority vote of the k closest points. It has no
training cost but O(n d) work per query, and distances are meaningless without feature scaling.
Its accuracy also degrades in high dimensions, where all points look equally far apart (the
curse of dimensionality).

Gaussian Naive Bayes assumes features are independent given the class, and normally
distributed. Then log P(c|x) = log P(c) + sum_j log N(x_j; mu_cj, var_cj) + const. The
assumption is usually false, but the *ranking* of classes is often still right.
"""

import numpy as np
from numpy.typing import ArrayLike

from cognivex_ml.classical._types import FloatArray


class KNNClassifier:
    def __init__(self, k: int = 5) -> None:
        self.k = k
        self.X_: FloatArray = np.zeros((0, 0))
        self.y_: FloatArray = np.zeros(0)

    def fit(self, X: ArrayLike, y: ArrayLike) -> "KNNClassifier":
        self.X_, self.y_ = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)
        return self

    def predict(self, X: ArrayLike) -> FloatArray:
        Q = np.asarray(X, dtype=np.float64)
        # ||q - x||^2 = ||q||^2 - 2 q.x + ||x||^2, computed for all pairs with one matmul.
        d2 = (Q**2).sum(1)[:, None] - 2 * Q @ self.X_.T + (self.X_**2).sum(1)[None, :]
        nearest = np.argpartition(d2, self.k - 1, axis=1)[:, : self.k]
        votes = self.y_[nearest].astype(int)
        return np.array([np.bincount(v).argmax() for v in votes], dtype=np.float64)


class GaussianNB:
    def __init__(self, var_smoothing: float = 1e-9) -> None:
        self.var_smoothing = var_smoothing
        self.classes_: FloatArray = np.zeros(0)
        self.theta_: FloatArray = np.zeros(0)
        self.var_: FloatArray = np.zeros(0)
        self.log_prior_: FloatArray = np.zeros(0)

    def fit(self, X: ArrayLike, y: ArrayLike) -> "GaussianNB":
        Xa, ya = np.asarray(X, dtype=np.float64), np.asarray(y)
        self.classes_ = np.unique(ya).astype(np.float64)
        eps = self.var_smoothing * Xa.var(axis=0).max()
        self.theta_ = np.array([Xa[ya == c].mean(0) for c in self.classes_])
        self.var_ = np.array([Xa[ya == c].var(0) + eps for c in self.classes_])
        self.log_prior_ = np.log(np.array([np.mean(ya == c) for c in self.classes_]))
        return self

    def joint_log_likelihood(self, X: ArrayLike) -> FloatArray:
        Xa = np.asarray(X, dtype=np.float64)
        ll = -0.5 * (
            np.log(2 * np.pi * self.var_)[None].sum(-1)
            + (((Xa[:, None, :] - self.theta_[None]) ** 2) / self.var_[None]).sum(-1)
        )
        result: FloatArray = ll + self.log_prior_
        return result

    def predict(self, X: ArrayLike) -> FloatArray:
        result: FloatArray = self.classes_[self.joint_log_likelihood(X).argmax(1)]
        return result
