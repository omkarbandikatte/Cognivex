import math

import numpy as np
import pytest

from cognivex_ml.linalg import add, cosine_similarity, dot, matmul, matvec, norm, transpose

rng = np.random.default_rng(0)


def test_dot_and_norm_match_numpy() -> None:
    a, b = rng.normal(size=50), rng.normal(size=50)
    assert dot(list(a), list(b)) == pytest.approx(float(a @ b))
    assert norm(list(a)) == pytest.approx(float(np.linalg.norm(a)))


def test_cosine_known_values() -> None:
    assert cosine_similarity([1, 2, 2], [2, 0, 1]) == pytest.approx(4 / (3 * math.sqrt(5)))
    assert cosine_similarity([1, 0], [0, 1]) == 0.0
    assert cosine_similarity([1, 1], [-1, -1]) == pytest.approx(-1.0)
    # Magnitude doesn't matter, only direction.
    assert cosine_similarity([1, 2], [10, 20]) == pytest.approx(1.0)


def test_cosine_zero_vector_raises() -> None:
    with pytest.raises(ValueError, match="zero vector"):
        cosine_similarity([0, 0], [1, 2])


def test_matmul_matches_numpy() -> None:
    a, b = rng.normal(size=(3, 4)), rng.normal(size=(4, 2))
    np.testing.assert_allclose(matmul(a.tolist(), b.tolist()), a @ b)
    np.testing.assert_allclose(matvec(a.tolist(), b[:, 0].tolist()), a @ b[:, 0])
    np.testing.assert_allclose(transpose(a.tolist()), a.T)


def test_shape_errors() -> None:
    with pytest.raises(ValueError):
        add([1, 2], [1])
    with pytest.raises(ValueError, match="inner dimensions"):
        matmul([[1, 2, 3]], [[1, 2]])
