"""Decision trees (CART), random forests and gradient boosting.

**CART** greedily picks the (feature, threshold) split that most reduces impurity:
* classification: Gini = 1 - sum_k p_k^2 (0 when a node is pure)
* regression: variance (the mean squared error around the node mean)
Trees are high-variance: small data changes produce different trees.

**Random forest** averages many deep trees, each trained on a bootstrap sample and a random
subset of features per split. Averaging decorrelated trees reduces variance (bagging).

**Gradient boosting** builds shallow trees *sequentially*. Each one fits the negative gradient
of the loss (for squared error, the residuals), scaled by a learning rate. That reduces bias.
For classification we boost log-odds: the gradient of log loss is (y - p).
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from cognivex_ml.classical._types import FloatArray
from cognivex_ml.optim.stable import sigmoid


@dataclass
class _Node:
    value: FloatArray  # class probabilities or [mean]
    feature: int = -1
    threshold: float = 0.0
    left: "_Node | None" = None
    right: "_Node | None" = None

    @property
    def is_leaf(self) -> bool:
        return self.left is None


def _gini(counts: FloatArray) -> FloatArray:
    total = counts.sum(axis=-1, keepdims=True)
    p = np.divide(counts, total, out=np.zeros_like(counts), where=total > 0)
    result: FloatArray = 1.0 - (p**2).sum(axis=-1)
    return result


class DecisionTree:
    def __init__(
        self,
        task: str = "classification",
        max_depth: int = 5,
        min_samples_leaf: int = 1,
        max_features: int | None = None,
        seed: int | None = None,
    ) -> None:
        if task not in {"classification", "regression"}:
            raise ValueError("task must be 'classification' or 'regression'")
        self.task, self.max_depth, self.min_samples_leaf = task, max_depth, min_samples_leaf
        self.max_features = max_features
        self.rng = np.random.default_rng(seed)
        self.n_classes_ = 0
        self.root_: _Node | None = None
        self.feature_importances_: FloatArray = np.zeros(0)

    def fit(self, X: ArrayLike, y: ArrayLike) -> "DecisionTree":
        Xa, ya = np.asarray(X, dtype=np.float64), np.asarray(y)
        if self.task == "classification":
            self.n_classes_ = int(ya.max()) + 1
        self.feature_importances_ = np.zeros(Xa.shape[1])
        self.root_ = self._grow(Xa, ya, depth=0)
        total = self.feature_importances_.sum()
        if total > 0:
            self.feature_importances_ /= total
        return self

    def _leaf_value(self, y: FloatArray) -> FloatArray:
        if self.task == "classification":
            counts = np.bincount(y.astype(int), minlength=self.n_classes_).astype(np.float64)
            result: FloatArray = counts / counts.sum()
            return result
        return np.array([y.mean()])

    def _impurity(self, y: FloatArray) -> float:
        if self.task == "classification":
            counts = np.bincount(y.astype(int), minlength=self.n_classes_).astype(np.float64)
            return float(_gini(counts))
        return float(y.var())

    def _best_split(self, X: FloatArray, y: FloatArray) -> tuple[int, float, float]:
        n, d = X.shape
        features = np.arange(d)
        if self.max_features is not None and self.max_features < d:
            features = self.rng.choice(d, self.max_features, replace=False)
        best = (-1, 0.0, 0.0)  # feature, threshold, impurity decrease
        parent = self._impurity(y) * n
        m = self.min_samples_leaf
        for f in features:
            order = np.argsort(X[:, f], kind="mergesort")
            xs, ys = X[order, f], y[order]
            # Valid split positions: between distinct x values, respecting min leaf size.
            pos = np.arange(m, n - m + 1)
            pos = pos[(pos > 0) & (pos < n)]
            pos = pos[xs[pos - 1] < xs[pos]]
            if pos.size == 0:
                continue
            if self.task == "classification":
                onehot = np.eye(self.n_classes_)[ys.astype(int)]
                cum = np.cumsum(onehot, axis=0)
                left = cum[pos - 1]
                right = cum[-1] - left
                cost = _gini(left) * pos + _gini(right) * (n - pos)
            else:
                cs, cs2 = np.cumsum(ys), np.cumsum(ys**2)
                ls, ls2 = cs[pos - 1], cs2[pos - 1]
                rs, rs2 = cs[-1] - ls, cs2[-1] - ls2
                # n * variance = sum(y^2) - (sum y)^2 / n
                cost = (ls2 - ls**2 / pos) + (rs2 - rs**2 / (n - pos))
            i = int(np.argmin(cost))
            gain = parent - float(cost[i])
            if gain > best[2] + 1e-12:
                best = (int(f), float((xs[pos[i] - 1] + xs[pos[i]]) / 2), gain)
        return best

    def _grow(self, X: FloatArray, y: FloatArray, depth: int) -> _Node:
        node = _Node(value=self._leaf_value(y))
        if depth >= self.max_depth or len(y) < 2 * self.min_samples_leaf:
            return node
        if self._impurity(y) == 0.0:
            return node
        f, thr, gain = self._best_split(X, y)
        if f < 0:
            return node
        self.feature_importances_[f] += gain
        mask = X[:, f] <= thr
        node.feature, node.threshold = f, thr
        node.left = self._grow(X[mask], y[mask], depth + 1)
        node.right = self._grow(X[~mask], y[~mask], depth + 1)
        return node

    def _predict_row(self, x: FloatArray) -> FloatArray:
        node = self.root_
        if node is None:
            raise RuntimeError("call fit() first")
        while node.left is not None and node.right is not None:
            node = node.left if x[node.feature] <= node.threshold else node.right
        return node.value

    def predict_proba(self, X: ArrayLike) -> FloatArray:
        return np.array([self._predict_row(x) for x in np.asarray(X, dtype=np.float64)])

    def predict(self, X: ArrayLike) -> FloatArray:
        out = self.predict_proba(X)
        if self.task == "classification":
            result: FloatArray = out.argmax(axis=1).astype(np.float64)
            return result
        flat: FloatArray = out[:, 0]
        return flat


class RandomForest:
    def __init__(
        self,
        task: str = "classification",
        n_trees: int = 50,
        max_depth: int = 8,
        max_features: str | int = "sqrt",
        seed: int = 0,
    ) -> None:
        self.task, self.n_trees, self.max_depth = task, n_trees, max_depth
        self.max_features, self.seed = max_features, seed
        self.trees_: list[DecisionTree] = []
        self.feature_importances_: FloatArray = np.zeros(0)

    def fit(self, X: ArrayLike, y: ArrayLike) -> "RandomForest":
        Xa, ya = np.asarray(X, dtype=np.float64), np.asarray(y)
        n, d = Xa.shape
        k = max(1, int(np.sqrt(d))) if self.max_features == "sqrt" else int(self.max_features)
        rng = np.random.default_rng(self.seed)
        self.trees_ = []
        for t in range(self.n_trees):
            idx = rng.integers(0, n, n)  # bootstrap sample (with replacement)
            tree = DecisionTree(self.task, self.max_depth, max_features=k, seed=self.seed + t)
            if self.task == "classification":
                tree.n_classes_ = int(ya.max()) + 1
            self.trees_.append(tree.fit(Xa[idx], ya[idx]))
        self.feature_importances_ = np.mean([t.feature_importances_ for t in self.trees_], axis=0)
        return self

    def predict_proba(self, X: ArrayLike) -> FloatArray:
        result: FloatArray = np.mean([t.predict_proba(X) for t in self.trees_], axis=0)
        return result

    def predict(self, X: ArrayLike) -> FloatArray:
        p = self.predict_proba(X)
        if self.task == "classification":
            result: FloatArray = p.argmax(axis=1).astype(np.float64)
            return result
        flat: FloatArray = p[:, 0]
        return flat


class GradientBoosting:
    def __init__(
        self,
        task: str = "regression",
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 3,
    ) -> None:
        self.task, self.n_estimators = task, n_estimators
        self.learning_rate, self.max_depth = learning_rate, max_depth
        self.init_ = 0.0
        self.trees_: list[DecisionTree] = []

    def fit(self, X: ArrayLike, y: ArrayLike) -> "GradientBoosting":
        Xa, ya = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)
        if self.task == "classification":
            p = np.clip(ya.mean(), 1e-6, 1 - 1e-6)
            self.init_ = float(np.log(p / (1 - p)))  # start from the base-rate log-odds
        else:
            self.init_ = float(ya.mean())
        f = np.full(len(ya), self.init_)
        self.trees_ = []
        for _ in range(self.n_estimators):
            target = ya - (sigmoid(f) if self.task == "classification" else f)  # -gradient
            tree = DecisionTree("regression", self.max_depth, min_samples_leaf=5).fit(Xa, target)
            f += self.learning_rate * tree.predict(Xa)
            self.trees_.append(tree)
        return self

    def decision_function(self, X: ArrayLike) -> FloatArray:
        Xa = np.asarray(X, dtype=np.float64)
        f = np.full(len(Xa), self.init_)
        for tree in self.trees_:
            f += self.learning_rate * tree.predict(Xa)
        return f

    def predict_proba(self, X: ArrayLike) -> FloatArray:
        return sigmoid(self.decision_function(X))

    def predict(self, X: ArrayLike) -> FloatArray:
        f = self.decision_function(X)
        if self.task == "classification":
            return (sigmoid(f) >= 0.5).astype(np.float64)
        return f
