"""Descriptive statistics.

`RunningStats` uses Welford's algorithm. The naive formula E[x^2] - E[x]^2 subtracts two large,
nearly equal numbers and loses precision (catastrophic cancellation). Welford updates the mean
and the sum of squared deviations incrementally, which is stable and works on streams.
"""

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass


def mean(xs: Sequence[float]) -> float:
    if not xs:
        raise ValueError("mean of empty sequence")
    return math.fsum(xs) / len(xs)


def variance(xs: Sequence[float], *, ddof: int = 0) -> float:
    """Variance with `ddof` delta degrees of freedom.

    ddof=0 is the population variance (divide by n). ddof=1 is the unbiased sample variance
    (divide by n - 1, Bessel's correction): the sample mean is fitted to the same data, which
    makes squared deviations slightly too small on average.
    """
    n = len(xs)
    if n - ddof <= 0:
        raise ValueError("not enough data points for this ddof")
    m = mean(xs)
    return math.fsum((x - m) ** 2 for x in xs) / (n - ddof)


def std(xs: Sequence[float], *, ddof: int = 0) -> float:
    return math.sqrt(variance(xs, ddof=ddof))


def percentile(xs: Sequence[float], q: float) -> float:
    """q-th percentile (0..100) with linear interpolation (NumPy's default method)."""
    if not xs:
        raise ValueError("percentile of empty sequence")
    if not 0.0 <= q <= 100.0:
        raise ValueError("q must be in [0, 100]")
    s = sorted(xs)
    pos = (len(s) - 1) * q / 100.0
    lo = math.floor(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] + (s[hi] - s[lo]) * frac


def median(xs: Sequence[float]) -> float:
    return percentile(xs, 50.0)


def zscores(xs: Sequence[float]) -> list[float]:
    """Standardise: z_i = (x_i - mean) / std. Constant input maps to zeros."""
    m, s = mean(xs), std(xs)
    if s == 0.0:
        return [0.0 for _ in xs]
    return [(x - m) / s for x in xs]


@dataclass
class RunningStats:
    """Streaming mean/variance (Welford). O(1) memory per stream."""

    n: int = 0
    _mean: float = 0.0
    _m2: float = 0.0

    def push(self, x: float) -> None:
        self.n += 1
        delta = x - self._mean
        self._mean += delta / self.n
        self._m2 += delta * (x - self._mean)

    def extend(self, xs: Iterable[float]) -> None:
        for x in xs:
            self.push(x)

    @property
    def mean(self) -> float:
        if self.n == 0:
            raise ValueError("no data")
        return self._mean

    def variance(self, *, ddof: int = 0) -> float:
        if self.n - ddof <= 0:
            raise ValueError("not enough data points for this ddof")
        return self._m2 / (self.n - ddof)
