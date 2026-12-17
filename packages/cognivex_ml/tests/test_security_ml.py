import numpy as np
import pytest

from cognivex_ml.security import (
    accuracy,
    dp_mean,
    estimate_from_randomized,
    fgsm,
    fit_logistic,
    gaussian_sigma,
    group_report,
    input_gradient,
    knn_suspicious,
    laplace_mechanism,
    membership_inference_auc,
    pgd,
    randomized_response,
    summary,
    targeted_flip,
)


def _data(seed: int = 0, n: int = 2000, d: int = 50) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 1, d)
    X = rng.normal(0, 1, (n, d))
    return X, (X @ w + rng.normal(0, 2, n) > 0).astype(float)


def _loss(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    p = np.clip(1 / (1 + np.exp(-(X @ w + b))), 1e-9, 1 - 1e-9)
    out: np.ndarray = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return out


def test_input_gradient_matches_finite_differences() -> None:
    X, y = _data()
    w, b = fit_logistic(X[:500], y[:500])
    x, e = X[:1], 1e-6
    num = [
        (_loss(x + e * np.eye(50)[j], y[:1], w, b) - _loss(x - e * np.eye(50)[j], y[:1], w, b))[0]
        / (2 * e)
        for j in range(5)
    ]
    assert np.allclose(num, input_gradient(x, y[:1], w, b)[0, :5], rtol=1e-4, atol=1e-9)


def test_attacks_and_adversarial_training() -> None:
    X, y = _data()
    w, b = fit_logistic(X[:1500], y[:1500])
    Xs, ys = X[1500:], y[1500:]
    clean = accuracy(Xs, ys, w, b)
    attacked = accuracy(fgsm(Xs, ys, w, b, 0.1), ys, w, b)
    assert clean > 0.85 and attacked < clean - 0.2  # eps=0.1 per feature is invisible-small
    assert np.abs(pgd(Xs, ys, w, b, 0.1, rng=np.random.default_rng(0)) - Xs).max() <= 0.1 + 1e-12
    # for a LINEAR model one signed step is already optimal: PGD can't do better than FGSM
    assert accuracy(pgd(Xs, ys, w, b, 0.1), ys, w, b) == pytest.approx(attacked)
    wa, ba = fit_logistic(X[:1500], y[:1500], adversarial_eps=0.1)
    assert accuracy(fgsm(Xs, ys, wa, ba, 0.2), ys, wa, ba) > accuracy(
        fgsm(Xs, ys, w, b, 0.2), ys, w, b
    )
    assert accuracy(Xs, ys, wa, ba) < clean  # robustness costs clean accuracy


def test_differential_privacy_mechanisms() -> None:
    rng = np.random.default_rng(0)
    noise = np.array([laplace_mechanism(0.0, 1.0, 0.5, rng) for _ in range(20000)])
    assert noise.std() == pytest.approx(np.sqrt(2) * 2, rel=0.05)  # Laplace(b): std = sqrt(2) b
    assert gaussian_sigma(1.0, 0.5, 1e-5) > gaussian_sigma(
        1.0, 0.9, 1e-5
    )  # more privacy, more noise
    with pytest.raises(ValueError):
        laplace_mechanism(1.0, 1.0, 0.0, rng)
    x = rng.uniform(0, 100, 5000)
    assert abs(dp_mean(x, 0, 100, 1.0, rng) - x.mean()) < 1.0  # large n: noise is negligible
    truth = rng.random(20000) < 0.3
    answers = randomized_response(truth, 0.5, rng)
    assert (answers != truth).mean() > 0.2  # individual answers are deniable ...
    assert estimate_from_randomized(answers, 0.5) == pytest.approx(
        0.3, abs=0.02
    )  # ... the rate isn't lost


def test_membership_inference_tracks_overfitting() -> None:
    def attack(d: int) -> float:
        r = np.random.default_rng(1)
        wt = r.normal(0, 1, d)
        Xm, Xn = r.normal(0, 1, (200, d)), r.normal(0, 1, (200, d))
        noise = 0.5 * np.sqrt(d)
        ym = (Xm @ wt + r.normal(0, noise, 200) > 0).astype(float)
        yn = (Xn @ wt + r.normal(0, noise, 200) > 0).astype(float)
        w, b = fit_logistic(Xm, ym, l2=0.0, epochs=2000)
        return membership_inference_auc(_loss(Xm, ym, w, b), _loss(Xn, yn, w, b))

    assert attack(150) > attack(20) + 0.05  # more parameters per example -> memorisation -> leakage
    same = np.array([0.5, 0.6, 0.7])
    assert membership_inference_auc(same, same) == pytest.approx(0.5)


def test_poisoning_random_is_caught_targeted_evades() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (600, 2))
    y = (X[:, 0] > 0).astype(float)
    idx = rng.choice(600, 60, replace=False)
    yr = y.copy()
    yr[idx] = 1 - yr[idx]
    caught = np.intersect1d(knn_suspicious(X, yr), idx)
    assert len(caught) >= 50  # random flips sit inside the other class: easy to spot
    yt, chosen = targeted_flip(X, y, 0.2, rng)
    assert len(np.intersect1d(knn_suspicious(X, yt), chosen)) <= 5  # boundary flips blend in
    Xte = rng.normal(0, 1, (1000, 2))
    yte = (Xte[:, 0] > 0).astype(float)
    assert accuracy(Xte, yte, *fit_logistic(X, yt)) < accuracy(Xte, yte, *fit_logistic(X, y)) - 0.05


def test_fairness_metrics() -> None:
    y = np.array([1, 0, 1, 0, 1, 0, 1, 0], dtype=float)
    pred = np.array([1, 1, 1, 0, 1, 0, 0, 0], dtype=float)
    score = pred * 0.8 + 0.1
    group = np.array(["a"] * 4 + ["b"] * 4)
    g = group_report(y, pred, score, group)
    assert g["a"]["selection_rate"] == 0.75 and g["b"]["selection_rate"] == 0.25
    assert g["a"]["tpr"] == 1.0 and g["b"]["tpr"] == 0.5 and g["a"]["fpr"] == 0.5
    s = summary(g)
    assert s["demographic_parity_difference"] == 0.5 and s[
        "disparate_impact_ratio"
    ] == pytest.approx(1 / 3, abs=1e-4)
    assert s["equal_opportunity_difference"] == 0.5 and s["equalized_odds_difference"] == 0.5
