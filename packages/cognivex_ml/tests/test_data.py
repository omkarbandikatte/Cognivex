import random
from collections import Counter

import numpy as np
import pytest

from cognivex_ml.data import (
    CountMinSketch,
    MinMaxScaler,
    OneHotEncoder,
    SlidingWindow,
    StandardScaler,
    StreamingZScoreDetector,
    reservoir_sample,
    tumbling_windows,
)


def test_tumbling_windows() -> None:
    events = [(0.5, 1.0), (1.0, 2.0), (9.9, 3.0), (10.0, 4.0), (25.0, 5.0)]
    assert list(tumbling_windows(events, 10.0)) == [
        (0.0, 6.0, 3),
        (10.0, 4.0, 1),
        (20.0, 5.0, 1),
    ]
    assert list(tumbling_windows([], 10.0)) == []


def test_sliding_window_evicts_old_events() -> None:
    w = SlidingWindow(span=10.0)
    w.push(0.0, 10.0)
    w.push(5.0, 20.0)
    assert w.mean == 15.0
    w.push(12.0, 30.0)  # event at t=0 has expired (0 <= 12 - 10)
    assert len(w) == 2
    assert w.mean == 25.0


def test_reservoir_sample_is_uniform() -> None:
    counts: Counter[int] = Counter()
    for seed in range(4000):
        counts.update(reservoir_sample(range(10), k=3, seed=seed))
    # Each item should appear in ~30% of samples (1200 of 4000).
    assert all(abs(c - 1200) < 150 for c in counts.values())
    assert reservoir_sample(range(2), k=5) == [0, 1]


def test_count_min_never_undercounts() -> None:
    rng = random.Random(1)
    words = [f"w{rng.randint(0, 500)}" for _ in range(20_000)]
    cms = CountMinSketch(width=512, depth=4)
    for w in words:
        cms.add(w)
    true = Counter(words)
    errors = [cms.estimate(w) - c for w, c in true.items()]
    assert min(errors) >= 0
    # error bound: eps = e / width, so error <= eps * total for most keys
    bound = np.e / 512 * len(words)
    assert np.mean([e <= bound for e in errors]) > 0.95


def test_streaming_zscore_detects_spike() -> None:
    det = StreamingZScoreDetector(threshold=3.0, warmup=20)
    rng = np.random.default_rng(0)
    flags = [det.update(float(v))[0] for v in rng.normal(100, 5, size=200)]
    assert sum(flags) <= 3
    is_anomaly, z = det.update(200.0)
    assert is_anomaly and z > 10


def test_standard_scaler_matches_formula_and_inverts() -> None:
    X = np.array([[1.0, 10.0], [2.0, 10.0], [3.0, 10.0]])
    s = StandardScaler().fit(X)
    Z = s.transform(X)
    np.testing.assert_allclose(Z[:, 0], (X[:, 0] - 2) / np.std(X[:, 0]))
    np.testing.assert_allclose(Z[:, 1], 0.0)  # constant column
    np.testing.assert_allclose(s.inverse_transform(Z), X)
    with pytest.raises(RuntimeError):
        StandardScaler().transform(X)


def test_minmax_and_onehot() -> None:
    m = MinMaxScaler().fit([[0.0], [5.0], [10.0]])
    np.testing.assert_allclose(m.transform([[5.0], [20.0]]), [[0.5], [2.0]])
    enc = OneHotEncoder().fit(["red", "blue", "red"])
    assert enc.categories_ == ["blue", "red"]
    np.testing.assert_array_equal(enc.transform(["red", "green"]), [[0, 1], [0, 0]])
