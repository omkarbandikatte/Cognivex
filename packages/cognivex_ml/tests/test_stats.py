import numpy as np
import pytest

from cognivex_ml.stats import (
    RunningStats,
    bayes_posterior,
    fit_line,
    mean,
    median,
    percentile,
    precision_from_rates,
    std,
    variance,
    zscores,
)

xs = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]


def test_descriptive_match_numpy() -> None:
    assert mean(xs) == 5.0
    assert variance(xs) == pytest.approx(np.var(xs))
    assert variance(xs, ddof=1) == pytest.approx(np.var(xs, ddof=1))
    assert std(xs) == 2.0
    assert median(xs) == 4.5
    for q in (0, 10, 25, 90, 100):
        assert percentile(xs, q) == pytest.approx(np.percentile(xs, q))


def test_zscores_have_zero_mean_unit_std() -> None:
    z = zscores(xs)
    assert mean(z) == pytest.approx(0.0, abs=1e-12)
    assert std(z) == pytest.approx(1.0)
    assert zscores([3.0, 3.0]) == [0.0, 0.0]


def test_welford_is_stable_where_naive_fails() -> None:
    # Huge offset + tiny spread: E[x^2] - E[x]^2 cancels catastrophically.
    data = [1e9 + v for v in (4.0, 7.0, 13.0, 16.0)]
    naive = np.mean(np.square(data)) - np.mean(data) ** 2
    rs = RunningStats()
    rs.extend(data)
    assert rs.variance() == pytest.approx(22.5)
    assert rs.mean == pytest.approx(1e9 + 10.0)
    assert abs(naive - 22.5) > 1.0  # naive formula is badly wrong


def test_bayes_rare_disease() -> None:
    # 1% prevalence, 99% sensitivity, 5% false positives -> only ~16.7% of positives are real.
    assert bayes_posterior(0.01, 0.99, 0.05) == pytest.approx(0.1667, abs=1e-4)
    assert precision_from_rates(0.01, 0.99, 0.05) == bayes_posterior(0.01, 0.99, 0.05)
    with pytest.raises(ValueError):
        bayes_posterior(1.5, 0.9, 0.1)


def test_fit_line_recovers_known_line() -> None:
    x = [0.0, 1.0, 2.0, 3.0, 4.0]
    fit = fit_line(x, [1.0 + 2.0 * v for v in x])
    assert fit.slope == pytest.approx(2.0)
    assert fit.intercept == pytest.approx(1.0)
    assert fit.r_squared == pytest.approx(1.0)
    assert fit.predict(10) == pytest.approx(21.0)
    slope, intercept = np.polyfit([1, 2, 3, 4], [2, 3, 5, 4], 1)
    fit2 = fit_line([1, 2, 3, 4], [2, 3, 5, 4])
    assert (fit2.slope, fit2.intercept) == pytest.approx((slope, intercept))
