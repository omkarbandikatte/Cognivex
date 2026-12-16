"""Optimisation and numerically stable functions."""

from cognivex_ml.optim.gradient_descent import (
    GDResult,
    gradient_descent,
    numerical_gradient,
)
from cognivex_ml.optim.stable import log_softmax, logsumexp, sigmoid, softmax

__all__ = [
    "GDResult",
    "gradient_descent",
    "log_softmax",
    "logsumexp",
    "numerical_gradient",
    "sigmoid",
    "softmax",
]
