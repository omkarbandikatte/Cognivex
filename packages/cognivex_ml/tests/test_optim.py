import numpy as np
import pytest

from cognivex_ml.optim import (
    gradient_descent,
    log_softmax,
    logsumexp,
    numerical_gradient,
    sigmoid,
    softmax,
)


def quad_loss(w: np.ndarray) -> float:
    return float(np.sum((w - 3.0) ** 2))


def quad_grad(w: np.ndarray) -> np.ndarray:
    return 2.0 * (w - 3.0)


def test_numerical_gradient_matches_analytic() -> None:
    w = np.array([1.0, -2.0, 0.5])
    np.testing.assert_allclose(numerical_gradient(quad_loss, w), quad_grad(w), rtol=1e-6)


def test_gd_converges_with_small_lr() -> None:
    res = gradient_descent(quad_loss, quad_grad, [0.0], lr=0.1)
    assert res.converged
    assert res.w[0] == pytest.approx(3.0, abs=1e-6)
    assert all(a >= b for a, b in zip(res.losses, res.losses[1:], strict=False))


def test_gd_lr_one_oscillates_and_large_lr_diverges() -> None:
    res = gradient_descent(quad_loss, quad_grad, [1.0], lr=1.0, max_steps=4)
    assert res.losses == [4.0, 4.0, 4.0, 4.0]  # 1 -> 5 -> 1 -> 5: never converges
    with pytest.raises(FloatingPointError), np.errstate(over="ignore", invalid="ignore"):
        gradient_descent(quad_loss, quad_grad, [1.0], lr=1.5, max_steps=5_000)


def test_softmax_is_stable_for_huge_inputs() -> None:
    p = softmax([1000.0, 1001.0, 1002.0])
    assert np.all(np.isfinite(p))
    assert p.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(p, softmax([0.0, 1.0, 2.0]))
    assert logsumexp([1000.0, 1000.0]) == pytest.approx(1000.0 + np.log(2))
    np.testing.assert_allclose(np.exp(log_softmax([[1.0, 2.0, 3.0]])), softmax([[1.0, 2.0, 3.0]]))


def test_sigmoid_extremes() -> None:
    s = sigmoid(np.array([-1000.0, 0.0, 1000.0]))
    np.testing.assert_allclose(s, [0.0, 0.5, 1.0])
