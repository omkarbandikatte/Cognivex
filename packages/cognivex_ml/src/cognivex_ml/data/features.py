"""Feature transformers with the scikit-learn `fit` / `transform` contract.

`fit` learns parameters from **training data only**. `transform` applies them. Fitting on
the full dataset before splitting leaks test-set information (data leakage), and the scores
then look better than the model will ever do in production.
"""

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


class StandardScaler:
    """z = (x - mean) / std, per column. Constant columns get std = 1 (output 0)."""

    def __init__(self) -> None:
        self.mean_: FloatArray | None = None
        self.scale_: FloatArray | None = None

    def fit(self, X: ArrayLike) -> "StandardScaler":
        a = np.asarray(X, dtype=np.float64)
        self.mean_ = a.mean(axis=0)
        std = a.std(axis=0)
        self.scale_ = np.where(std == 0.0, 1.0, std)
        return self

    def transform(self, X: ArrayLike) -> FloatArray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("call fit() first")
        result: FloatArray = (np.asarray(X, dtype=np.float64) - self.mean_) / self.scale_
        return result

    def fit_transform(self, X: ArrayLike) -> FloatArray:
        return self.fit(X).transform(X)

    def inverse_transform(self, Z: ArrayLike) -> FloatArray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("call fit() first")
        result: FloatArray = np.asarray(Z, dtype=np.float64) * self.scale_ + self.mean_
        return result


class MinMaxScaler:
    """x' = (x - min) / (max - min), mapping training data into [0, 1]."""

    def __init__(self) -> None:
        self.min_: FloatArray | None = None
        self.range_: FloatArray | None = None

    def fit(self, X: ArrayLike) -> "MinMaxScaler":
        a = np.asarray(X, dtype=np.float64)
        self.min_ = a.min(axis=0)
        rng = a.max(axis=0) - self.min_
        self.range_ = np.where(rng == 0.0, 1.0, rng)
        return self

    def transform(self, X: ArrayLike) -> FloatArray:
        if self.min_ is None or self.range_ is None:
            raise RuntimeError("call fit() first")
        result: FloatArray = (np.asarray(X, dtype=np.float64) - self.min_) / self.range_
        return result

    def fit_transform(self, X: ArrayLike) -> FloatArray:
        return self.fit(X).transform(X)


class OneHotEncoder:
    """Categorical column -> binary indicator columns.

    Categories unseen during `fit` become all-zero rows (`handle_unknown="ignore"`), because
    production data always contains values the training set never had.
    """

    def __init__(self) -> None:
        self.categories_: list[str] | None = None

    def fit(self, values: Sequence[str]) -> "OneHotEncoder":
        self.categories_ = sorted(set(values))
        return self

    def transform(self, values: Sequence[str]) -> FloatArray:
        if self.categories_ is None:
            raise RuntimeError("call fit() first")
        index = {c: i for i, c in enumerate(self.categories_)}
        out = np.zeros((len(values), len(self.categories_)))
        for row, v in enumerate(values):
            if v in index:
                out[row, index[v]] = 1.0
        return out

    def fit_transform(self, values: Sequence[str]) -> FloatArray:
        return self.fit(values).transform(values)
