"""Evaluation metrics.

Classification (binary, positive class = 1):
* precision = TP / (TP + FP): of what we flagged, how much was right?
* recall    = TP / (TP + FN): of what was really positive, how much did we catch?
* F1 = harmonic mean of precision and recall. It punishes imbalance between the two.
* ROC AUC = P(score of a random positive > score of a random negative). It's threshold-free.
* log loss = -mean(y log p + (1 - y) log(1 - p)). It rewards calibrated probabilities.
Accuracy is misleading on imbalanced data: predicting "no churn" for everyone can score 90%.

Regression: MAE (robust, same units), RMSE (punishes large errors), R^2 (variance explained),
MAPE (relative, undefined at zero).
"""

import numpy as np
from numpy.typing import ArrayLike

from cognivex_ml.classical._types import FloatArray


def confusion_matrix(y_true: ArrayLike, y_pred: ArrayLike) -> FloatArray:
    """[[TN, FP], [FN, TP]] for binary labels {0, 1}."""
    t, p = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    m = np.zeros((2, 2))
    np.add.at(m, (t, p), 1)
    return m


def accuracy(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def precision_recall_f1(y_true: ArrayLike, y_pred: ArrayLike) -> tuple[float, float, float]:
    (_, fp), (fn, tp) = confusion_matrix(y_true, y_pred)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return float(precision), float(recall), float(f1)


def roc_auc(y_true: ArrayLike, scores: ArrayLike) -> float:
    """AUC via the rank-sum (Mann-Whitney U) identity, with ties given average ranks."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=np.float64)
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUC needs both classes")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1  # average rank for ties
        i = j + 1
    u = ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2
    return float(u / (n_pos * n_neg))


def log_loss(y_true: ArrayLike, proba: ArrayLike, eps: float = 1e-15) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(proba, dtype=np.float64), eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier_score(y_true: ArrayLike, proba: ArrayLike) -> float:
    return float(np.mean((np.asarray(proba) - np.asarray(y_true)) ** 2))


def mae(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def r2_score(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    y, p = np.asarray(y_true, dtype=np.float64), np.asarray(y_pred, dtype=np.float64)
    ss_res = np.sum((y - p) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot else 0.0


def mape(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    y, p = np.asarray(y_true, dtype=np.float64), np.asarray(y_pred, dtype=np.float64)
    if np.any(y == 0):
        raise ValueError("MAPE is undefined when y_true contains zeros")
    return float(np.mean(np.abs((y - p) / y)))
