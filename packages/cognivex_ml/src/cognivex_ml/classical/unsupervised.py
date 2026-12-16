"""Unsupervised learning: k-means, PCA and isolation forest.

**k-means** alternates two steps until assignments stop changing: assign each point to the
nearest centroid, then move each centroid to the mean of its points. Each step can only lower
the within-cluster sum of squares (inertia), so it converges, but to a *local* optimum. k-means++
seeding (pick far-apart starting centroids) makes bad optima much rarer.

**PCA** finds orthogonal directions of maximum variance: the eigenvectors of the covariance
matrix, sorted by eigenvalue. We use the SVD of the centred data, X = U S V^T. The rows of V^T
are the components, and the explained variance is S^2 / (n - 1).

**Isolation forest:** anomalies are "few and different", so random axis-aligned splits isolate
them in fewer steps. The score is 2^(-E[path length] / c(n)), where c(n) is the average path
length of an unsuccessful binary-search-tree lookup. Scores near 1 are anomalies.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from cognivex_ml.classical._types import FloatArray, IntArray


class KMeans:
    def __init__(self, k: int, max_iter: int = 300, n_init: int = 5, seed: int = 0) -> None:
        self.k, self.max_iter, self.n_init, self.seed = k, max_iter, n_init, seed
        self.centroids_: FloatArray = np.zeros((0, 0))
        self.labels_: IntArray = np.zeros(0, dtype=np.int64)
        self.inertia_ = np.inf

    @staticmethod
    def _sq_dist(X: FloatArray, C: FloatArray) -> FloatArray:
        result: FloatArray = ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1)
        return result

    def _init_pp(self, X: FloatArray, rng: np.random.Generator) -> FloatArray:
        centroids = [X[rng.integers(len(X))]]
        for _ in range(1, self.k):
            d2 = self._sq_dist(X, np.array(centroids)).min(1)
            # Sample proportionally to squared distance: far points are likely picks.
            centroids.append(X[rng.choice(len(X), p=d2 / d2.sum())])
        return np.array(centroids)

    def fit(self, X: ArrayLike) -> "KMeans":
        Xa = np.asarray(X, dtype=np.float64)
        rng = np.random.default_rng(self.seed)
        for _ in range(self.n_init):
            C = self._init_pp(Xa, rng)
            labels = np.zeros(len(Xa), dtype=np.int64)
            for it in range(self.max_iter):
                new = self._sq_dist(Xa, C).argmin(1)
                if it > 0 and np.array_equal(new, labels):
                    break
                labels = new
                for j in range(self.k):
                    if np.any(labels == j):
                        C[j] = Xa[labels == j].mean(0)
            inertia = float(self._sq_dist(Xa, C)[np.arange(len(Xa)), labels].sum())
            if inertia < self.inertia_:
                self.inertia_, self.centroids_, self.labels_ = inertia, C, labels
        return self

    def predict(self, X: ArrayLike) -> IntArray:
        result: IntArray = self._sq_dist(np.asarray(X, dtype=np.float64), self.centroids_).argmin(1)
        return result


class PCA:
    def __init__(self, n_components: int) -> None:
        self.n_components = n_components
        self.mean_: FloatArray = np.zeros(0)
        self.components_: FloatArray = np.zeros((0, 0))
        self.explained_variance_: FloatArray = np.zeros(0)
        self.explained_variance_ratio_: FloatArray = np.zeros(0)

    def fit(self, X: ArrayLike) -> "PCA":
        Xa = np.asarray(X, dtype=np.float64)
        self.mean_ = Xa.mean(0)
        _, S, Vt = np.linalg.svd(Xa - self.mean_, full_matrices=False)
        # Sign convention: make the largest |loading| of each component positive (deterministic).
        signs = np.sign(Vt[np.arange(len(Vt)), np.abs(Vt).argmax(1)])
        Vt *= signs[:, None]
        var = S**2 / (len(Xa) - 1)
        self.components_ = Vt[: self.n_components]
        self.explained_variance_ = var[: self.n_components]
        self.explained_variance_ratio_ = var[: self.n_components] / var.sum()
        return self

    def transform(self, X: ArrayLike) -> FloatArray:
        result: FloatArray = (np.asarray(X, dtype=np.float64) - self.mean_) @ self.components_.T
        return result

    def inverse_transform(self, Z: ArrayLike) -> FloatArray:
        result: FloatArray = np.asarray(Z, dtype=np.float64) @ self.components_ + self.mean_
        return result


def _c(n: int) -> float:
    """Average path length of an unsuccessful BST search over n points."""
    if n <= 1:
        return 0.0
    return float(2 * (np.log(n - 1) + np.euler_gamma) - 2 * (n - 1) / n)


@dataclass
class _ITree:
    size: int
    feature: int = -1
    threshold: float = 0.0
    left: "_ITree | None" = None
    right: "_ITree | None" = None


class IsolationForest:
    def __init__(self, n_trees: int = 100, sample_size: int = 256, seed: int = 0) -> None:
        self.n_trees, self.sample_size, self.seed = n_trees, sample_size, seed
        self.trees_: list[_ITree] = []
        self.psi_ = 0

    def _build(self, X: FloatArray, depth: int, limit: int, rng: np.random.Generator) -> _ITree:
        if depth >= limit or len(X) <= 1:
            return _ITree(size=len(X))
        f = int(rng.integers(X.shape[1]))
        lo, hi = X[:, f].min(), X[:, f].max()
        if lo == hi:
            return _ITree(size=len(X))
        thr = float(rng.uniform(lo, hi))
        mask = X[:, f] < thr
        return _ITree(
            len(X),
            f,
            thr,
            self._build(X[mask], depth + 1, limit, rng),
            self._build(X[~mask], depth + 1, limit, rng),
        )

    def fit(self, X: ArrayLike) -> "IsolationForest":
        Xa = np.asarray(X, dtype=np.float64)
        rng = np.random.default_rng(self.seed)
        self.psi_ = min(self.sample_size, len(Xa))
        limit = int(np.ceil(np.log2(max(self.psi_, 2))))
        self.trees_ = [
            self._build(Xa[rng.choice(len(Xa), self.psi_, replace=False)], 0, limit, rng)
            for _ in range(self.n_trees)
        ]
        return self

    def _path(self, x: FloatArray, node: _ITree, depth: int) -> float:
        while node.left is not None and node.right is not None:
            node = node.left if x[node.feature] < node.threshold else node.right
            depth += 1
        return depth + _c(node.size)

    def score_samples(self, X: ArrayLike) -> FloatArray:
        """Anomaly score in (0, 1]; higher = more anomalous."""
        Xa = np.asarray(X, dtype=np.float64)
        paths = np.array([[self._path(x, t, 0) for t in self.trees_] for x in Xa]).mean(1)
        result: FloatArray = 2.0 ** (-paths / _c(self.psi_))
        return result
