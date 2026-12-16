"""Numerically stable building blocks used by every neural network and classifier.

exp(1000) overflows float64 (max ~1.8e308), so a naive softmax returns nan. The fix uses the
identity softmax(x) = softmax(x - c) for any constant c: choose c = max(x), so the largest
exponent is exp(0) = 1 and nothing can overflow.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def logsumexp(x: ArrayLike, axis: int = -1) -> FloatArray:
    """log(sum(exp(x))) computed as m + log(sum(exp(x - m)))."""
    a = np.asarray(x, dtype=np.float64)
    m = np.max(a, axis=axis, keepdims=True)
    out = m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))
    return np.squeeze(out, axis=axis)


def softmax(x: ArrayLike, axis: int = -1) -> FloatArray:
    a = np.asarray(x, dtype=np.float64)
    shifted = a - np.max(a, axis=axis, keepdims=True)
    e = np.exp(shifted)
    result: FloatArray = e / np.sum(e, axis=axis, keepdims=True)
    return result


def log_softmax(x: ArrayLike, axis: int = -1) -> FloatArray:
    """log(softmax(x)) without computing softmax first (avoids log(0) = -inf)."""
    a = np.asarray(x, dtype=np.float64)
    result: FloatArray = a - np.expand_dims(logsumexp(a, axis=axis), axis)
    return result


def sigmoid(x: ArrayLike) -> FloatArray:
    """1 / (1 + exp(-x)), split by sign so exp never receives a large positive argument."""
    a = np.asarray(x, dtype=np.float64)
    out = np.empty_like(a)
    pos = a >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-a[pos]))
    e = np.exp(a[~pos])
    out[~pos] = e / (1.0 + e)
    return out
