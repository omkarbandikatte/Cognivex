"""Statistics for comparing models: is the challenger REALLY better than the champion?

Two models scored on the same test set are paired, so use paired tests: they remove the
variation due to which examples happened to be in the test set.
"""

from collections.abc import Callable

import numpy as np
from scipy.stats import binom

FloatArray = np.ndarray[tuple[int, ...], np.dtype[np.float64]]
Metric = Callable[[FloatArray, FloatArray], float]


def mcnemar(y: FloatArray, pred_a: FloatArray, pred_b: FloatArray) -> tuple[int, int, float]:
    """McNemar's exact test on the discordant pairs.

    b = cases A got right and B got wrong; c = the reverse. Under H0 (equal accuracy) each
    discordant case is a fair coin, so b ~ Binomial(b + c, 0.5). Cases both got right (or both
    wrong) carry no information about which is better. Returns (b, c, two-sided p)."""
    a_ok, b_ok = pred_a == y, pred_b == y
    b = int(np.sum(a_ok & ~b_ok))
    c = int(np.sum(~a_ok & b_ok))
    n = b + c
    if n == 0:
        return b, c, 1.0
    p = float(min(1.0, 2 * binom.cdf(min(b, c), n, 0.5)))
    return b, c, p


def paired_bootstrap(
    y: FloatArray,
    score_a: FloatArray,
    score_b: FloatArray,
    metric: Metric,
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Percentile bootstrap CI for metric(B) - metric(A), resampling EXAMPLES (both models get
    the same resample, preserving the pairing). Returns (observed diff, 2.5%, 97.5%).
    If the interval excludes 0, the difference is unlikely to be resampling noise."""
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:  # AUC needs both classes
            continue
        diffs.append(metric(y[idx], score_b[idx]) - metric(y[idx], score_a[idx]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return metric(y, score_b) - metric(y, score_a), float(lo), float(hi)


def latency_summary(samples_ms: FloatArray) -> dict[str, float]:
    """Tail latency matters more than the mean: users feel p99, and averages hide it."""
    p50, p95, p99 = np.percentile(samples_ms, [50, 95, 99])
    return {
        "p50_ms": round(float(p50), 3),
        "p95_ms": round(float(p95), 3),
        "p99_ms": round(float(p99), 3),
        "mean_ms": round(float(np.mean(samples_ms)), 3),
        "n": len(samples_ms),
    }
