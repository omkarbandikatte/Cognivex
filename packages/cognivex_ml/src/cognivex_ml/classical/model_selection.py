"""Splitting, cross-validation, calibration, tuning and explainability.

* Random K-fold assumes rows are independent. **Time-series data needs forward-chaining
  splits** (train on the past, test on the future), or the model is evaluated on information
  it couldn't have had.
* **Calibration:** a "70%" prediction should be right 70% of the time. Platt scaling fits a
  1-D logistic regression on held-out scores; the reliability curve checks the result.
* **Permutation importance:** shuffle one feature and measure how much the metric drops. It's
  model-agnostic and computed on held-out data, unlike impurity importance (which is biased
  towards high-cardinality features).
"""

import functools
import itertools
from collections.abc import Callable, Iterator
from typing import Any, Protocol

import numpy as np
from numpy.typing import ArrayLike

from cognivex_ml.classical._types import FloatArray, IntArray
from cognivex_ml.classical.linear import LogisticRegression


class _Model(Protocol):
    def fit(self, X: Any, y: Any) -> Any: ...
    def predict(self, X: Any) -> FloatArray: ...


def train_test_split(
    X: ArrayLike, y: ArrayLike, test_size: float = 0.25, seed: int = 0, stratify: bool = False
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    Xa, ya = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)
    rng = np.random.default_rng(seed)
    if stratify:
        test_idx = np.concatenate(
            [
                rng.permutation(np.flatnonzero(ya == c))[: round(test_size * np.sum(ya == c))]
                for c in np.unique(ya)
            ]
        )
    else:
        test_idx = rng.permutation(len(ya))[: round(test_size * len(ya))]
    mask = np.zeros(len(ya), dtype=bool)
    mask[test_idx] = True
    return Xa[~mask], Xa[mask], ya[~mask], ya[mask]


def kfold_indices(n: int, k: int = 5, seed: int = 0) -> Iterator[tuple[IntArray, IntArray]]:
    idx = np.random.default_rng(seed).permutation(n)
    for fold in np.array_split(idx, k):
        yield np.setdiff1d(idx, fold), fold


def time_series_splits(
    n: int, n_splits: int = 3, test_size: int | None = None
) -> Iterator[tuple[IntArray, IntArray]]:
    """Expanding window: train on [0, t), test on [t, t + test_size)."""
    test_size = test_size or n // (n_splits + 1)
    for i in range(n_splits):
        end = n - (n_splits - 1 - i) * test_size
        yield np.arange(0, end - test_size), np.arange(end - test_size, end)


def cross_val_score(
    make_model: Callable[[], _Model],
    X: ArrayLike,
    y: ArrayLike,
    metric: Callable[[FloatArray, FloatArray], float],
    k: int = 5,
    seed: int = 0,
) -> list[float]:
    Xa, ya = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)
    scores = []
    for tr, te in kfold_indices(len(ya), k, seed):
        model = make_model()
        model.fit(Xa[tr], ya[tr])
        scores.append(metric(ya[te], model.predict(Xa[te])))
    return scores


def grid_search(
    make_model: Callable[..., _Model],
    grid: dict[str, list[Any]],
    X: ArrayLike,
    y: ArrayLike,
    metric: Callable[[FloatArray, FloatArray], float],
    k: int = 3,
) -> tuple[dict[str, Any], float]:
    """Exhaustive search; returns the params with the best mean CV score (higher is better)."""
    best: tuple[dict[str, Any], float] = ({}, -np.inf)
    keys = list(grid)
    for values in itertools.product(*(grid[k_] for k_ in keys)):
        params = dict(zip(keys, values, strict=True))
        factory = functools.partial(make_model, **params)
        score = float(np.mean(cross_val_score(factory, X, y, metric, k)))
        if score > best[1]:
            best = (params, score)
    return best


class PlattCalibrator:
    """Maps raw scores to calibrated probabilities: P = sigmoid(a * score + b)."""

    def __init__(self) -> None:
        self.lr = LogisticRegression(lr=0.5, epochs=3_000)

    def fit(self, scores: ArrayLike, y: ArrayLike) -> "PlattCalibrator":
        self.lr.fit(np.asarray(scores, dtype=np.float64).reshape(-1, 1), y)
        return self

    def predict_proba(self, scores: ArrayLike) -> FloatArray:
        return self.lr.predict_proba(np.asarray(scores, dtype=np.float64).reshape(-1, 1))


def reliability_curve(
    y_true: ArrayLike, proba: ArrayLike, bins: int = 10
) -> tuple[FloatArray, FloatArray, IntArray]:
    """Per bin: mean predicted probability, observed positive rate and count."""
    y, p = np.asarray(y_true, dtype=np.float64), np.asarray(proba, dtype=np.float64)
    which = np.minimum((p * bins).astype(int), bins - 1)
    counts = np.bincount(which, minlength=bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_p = np.bincount(which, p, bins) / counts
        frac = np.bincount(which, y, bins) / counts
    keep = counts > 0
    return mean_p[keep], frac[keep], counts[keep].astype(np.int64)


def expected_calibration_error(y_true: ArrayLike, proba: ArrayLike, bins: int = 10) -> float:
    mean_p, frac, counts = reliability_curve(y_true, proba, bins)
    return float(np.sum(counts * np.abs(mean_p - frac)) / counts.sum())


def permutation_importance(
    model: _Model,
    X: ArrayLike,
    y: ArrayLike,
    metric: Callable[[FloatArray, FloatArray], float],
    n_repeats: int = 5,
    seed: int = 0,
) -> FloatArray:
    Xa, ya = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)
    rng = np.random.default_rng(seed)
    base = metric(ya, model.predict(Xa))
    drops = np.zeros(Xa.shape[1])
    for j in range(Xa.shape[1]):
        for _ in range(n_repeats):
            Xp = Xa.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            drops[j] += base - metric(ya, model.predict(Xp))
    result: FloatArray = drops / n_repeats
    return result
