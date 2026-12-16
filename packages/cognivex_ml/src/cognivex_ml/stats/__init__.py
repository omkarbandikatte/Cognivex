"""Descriptive statistics and probability from scratch."""

from cognivex_ml.stats.descriptive import (
    RunningStats,
    mean,
    median,
    percentile,
    std,
    variance,
    zscores,
)
from cognivex_ml.stats.probability import bayes_posterior, precision_from_rates
from cognivex_ml.stats.regression import LineFit, fit_line

__all__ = [
    "LineFit",
    "RunningStats",
    "bayes_posterior",
    "fit_line",
    "mean",
    "median",
    "percentile",
    "precision_from_rates",
    "std",
    "variance",
    "zscores",
]
