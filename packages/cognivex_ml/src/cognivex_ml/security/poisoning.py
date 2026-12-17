"""Training-data poisoning by label flipping, and a k-NN label-consistency defence.

An attacker who controls some training labels (e.g. via a feedback form) flips them in a
targeted region to move the decision boundary. Defence: flag points whose label disagrees
with most of their nearest neighbours; poisoned labels sit inside the other class's region.
"""

import numpy as np

FloatArray = np.ndarray[tuple[int, ...], np.dtype[np.float64]]
IntArray = np.ndarray[tuple[int, ...], np.dtype[np.int64]]


def targeted_flip(
    X: FloatArray, y: FloatArray, fraction: float, rng: np.random.Generator
) -> tuple[FloatArray, IntArray]:
    """Flip the labels of the `fraction` of class-1 points closest to the boundary direction
    (smallest first feature), which shifts the boundary most per flipped label."""
    ones = np.flatnonzero(y == 1)
    k = int(len(ones) * fraction)
    chosen = ones[np.argsort(X[ones, 0])[:k]]
    y2 = y.copy()
    y2[chosen] = 0
    return y2, chosen.astype(np.int64)


def knn_suspicious(X: FloatArray, y: FloatArray, k: int = 10, threshold: float = 0.7) -> IntArray:
    """Indices whose label disagrees with >= threshold of their k nearest neighbours. O(n^2)
    distances: fine for audits of thousands of rows; use an ANN index (Phase 08) beyond."""
    d = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d, np.inf)
    nn = np.argsort(d, axis=1)[:, :k]
    disagree = (y[nn] != y[:, None]).mean(1)
    flagged: IntArray = np.flatnonzero(disagree >= threshold).astype(np.int64)
    return flagged
