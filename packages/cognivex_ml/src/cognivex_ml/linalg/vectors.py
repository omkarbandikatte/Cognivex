"""Vectors and matrices as lists of floats.

Deliberately slow and explicit: each function is the textbook definition written as a loop, so
you can see exactly which numbers are multiplied and added. NumPy does the same maths in C with
SIMD and cache-friendly memory layouts. The tests compare every function with NumPy.
"""

import math
from collections.abc import Sequence

Vector = Sequence[float]
Matrix = Sequence[Sequence[float]]


def _check_same_length(a: Vector, b: Vector) -> None:
    if len(a) != len(b):
        raise ValueError(f"length mismatch: {len(a)} != {len(b)}")


def add(a: Vector, b: Vector) -> list[float]:
    """Element-wise sum: (a + b)_i = a_i + b_i."""
    _check_same_length(a, b)
    return [x + y for x, y in zip(a, b, strict=True)]


def scale(c: float, a: Vector) -> list[float]:
    """Scalar multiplication: (c a)_i = c * a_i."""
    return [c * x for x in a]


def dot(a: Vector, b: Vector) -> float:
    """Dot product: a . b = sum_i a_i b_i.

    Geometric meaning: |a| |b| cos(theta). Positive when the vectors point the same way,
    zero when they are orthogonal, negative when they point apart. O(n) time.
    """
    _check_same_length(a, b)
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def norm(a: Vector) -> float:
    """Euclidean (L2) length: |a| = sqrt(a . a)."""
    return math.sqrt(dot(a, a))


def cosine_similarity(a: Vector, b: Vector) -> float:
    """cos(theta) = (a . b) / (|a| |b|), always in [-1, 1].

    Measures direction only, so it ignores magnitude. That's why it's used to compare
    embeddings: two documents about the same topic point the same way even if one is longer.
    Raises for zero vectors because the angle is undefined.
    """
    na, nb = norm(a), norm(b)
    if na == 0.0 or nb == 0.0:
        raise ValueError("cosine similarity is undefined for a zero vector")
    # Clamp: floating-point rounding can give 1.0000000000000002.
    return max(-1.0, min(1.0, dot(a, b) / (na * nb)))


def transpose(m: Matrix) -> list[list[float]]:
    """(M^T)_{ij} = M_{ji}."""
    if not m:
        return []
    return [list(col) for col in zip(*m, strict=True)]


def matvec(m: Matrix, v: Vector) -> list[float]:
    """Matrix-vector product: each output entry is a row of M dotted with v."""
    return [dot(row, v) for row in m]


def matmul(a: Matrix, b: Matrix) -> list[list[float]]:
    """Matrix product C = A B with C_{ij} = sum_k A_{ik} B_{kj}.

    Shapes: (n x k) @ (k x m) -> (n x m). The inner dimensions must agree. O(n k m) time.
    """
    if a and b and len(a[0]) != len(b):
        raise ValueError(f"inner dimensions differ: {len(a[0])} != {len(b)}")
    bt = transpose(b)
    return [[dot(row, col) for col in bt] for row in a]
