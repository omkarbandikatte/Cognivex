from pathlib import Path

import numpy as np
import pytest
from scipy.stats import chi2_contingency, ks_2samp
from sklearn.metrics import roc_auc_score

from cognivex_ml.mlops import (
    PageHinkley,
    Tracker,
    chi_square_categorical,
    data_fingerprint,
    js_divergence,
    ks_statistic,
    latency_summary,
    mcnemar,
    paired_bootstrap,
    psi,
)


def test_drift_statistics_match_references() -> None:
    rng = np.random.default_rng(0)
    ref, same, shifted = rng.normal(0, 1, 5000), rng.normal(0, 1, 5000), rng.normal(0.5, 1, 5000)
    assert ks_statistic(ref, shifted) == pytest.approx(ks_2samp(ref, shifted).statistic)
    assert psi(ref, same) < 0.02 < 0.1 < psi(ref, shifted)
    skew = rng.lognormal(3, 1, 5000)
    assert psi(skew, rng.lognormal(3, 1, 5000)) < 0.02  # quantile bins handle skewed features
    stat, p = chi_square_categorical(["a"] * 50 + ["b"] * 50, ["a"] * 80 + ["b"] * 20)
    ref_stat, ref_p, _, _ = chi2_contingency([[50, 50], [80, 20]], correction=False)
    assert stat == pytest.approx(ref_stat) and p == pytest.approx(ref_p)


def test_js_divergence_bounds() -> None:
    p = np.array([1.0, 0.0])
    assert js_divergence(p, p) == 0.0
    assert js_divergence(p, np.array([0.0, 1.0])) == pytest.approx(
        1.0
    )  # disjoint: maximum, still finite


def test_page_hinkley_detects_a_mean_shift() -> None:
    rng = np.random.default_rng(1)
    ph = PageHinkley()
    stream = np.concatenate([rng.binomial(1, 0.1, 500), rng.binomial(1, 0.4, 500)]).astype(float)
    alarms = [i for i, x in enumerate(stream) if ph.update(float(x))]
    assert alarms and 500 <= alarms[0] < 600  # no false alarm before the change; fast after


def test_mcnemar_and_bootstrap() -> None:
    y = np.array([1] * 100)
    a = np.array([1] * 80 + [0] * 20)
    b = np.array([1] * 80 + [1] * 15 + [0] * 5)  # fixes 15 of A's errors, breaks none
    disc_b, disc_c, p = mcnemar(y, a, b)
    assert (disc_b, disc_c) == (0, 15) and p < 0.001
    assert mcnemar(y, a, a)[2] == 1.0

    rng = np.random.default_rng(2)
    yy = rng.integers(0, 2, 600)
    good = yy + rng.normal(0, 0.6, 600)
    better = yy + rng.normal(0, 0.4, 600)
    diff, lo, hi = paired_bootstrap(
        yy.astype(float), good, better, lambda t, s: float(roc_auc_score(t, s)), 500
    )
    assert lo < diff < hi and lo > 0  # B is better, and the interval excludes zero
    _, lo2, hi2 = paired_bootstrap(
        yy.astype(float), good, good + 1e-9, lambda t, s: float(roc_auc_score(t, s)), 200
    )
    assert lo2 <= 0 <= hi2


def test_tracker_and_fingerprint(tmp_path: Path) -> None:
    x = np.arange(10.0)
    assert (
        data_fingerprint(x) == data_fingerprint(x.copy()) != data_fingerprint(x.astype(np.float32))
    )
    tr = Tracker(tmp_path)
    for lr, acc in [(0.1, 0.81), (0.01, 0.86)]:
        run = tr.start("churn", {"lr": lr}, data=data_fingerprint(x))
        run.log_metric("acc", acc)
        tr.end(run)
    best = tr.best("churn", "acc")
    assert best is not None and best["params"]["lr"] == 0.01 and "python" in best["tags"]
    assert tr.best("missing", "acc") is None


def test_latency_summary() -> None:
    s = latency_summary(np.array([1.0] * 98 + [50.0, 100.0]))
    assert s["p50_ms"] == 1.0 and s["p99_ms"] > 40 and s["mean_ms"] < 3  # the mean hides the tail
