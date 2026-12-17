"""Decoding strategies: turning next-token logits into a choice.

* greedy: argmax. Deterministic, but repetitive.
* temperature T: softmax(logits / T). T < 1 sharpens, T > 1 flattens; T -> 0 is greedy.
* top-k: keep the k most likely tokens, renormalise.
* top-p (nucleus): keep the smallest set whose cumulative probability >= p. It adapts to how
  confident the model is.
"""

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def filter_logits(
    logits: FloatArray,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> FloatArray:
    if temperature <= 0:
        raise ValueError("temperature must be > 0 (use greedy for argmax)")
    z = logits.astype(np.float64) / temperature
    if top_k is not None and top_k < len(z):
        kth = np.sort(z)[-top_k]
        z = np.where(z < kth, -np.inf, z)
    if top_p is not None and top_p < 1.0:
        order = np.argsort(-z)
        probs = np.exp(z[order] - z[order].max())
        probs /= probs.sum()
        cum = np.cumsum(probs)
        cut = int(np.searchsorted(cum, top_p)) + 1  # include the token that crosses p
        z_new = np.full_like(z, -np.inf)
        z_new[order[:cut]] = z[order[:cut]]
        z = z_new
    return z


def sample(
    logits: FloatArray,
    rng: np.random.Generator,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> int:
    z = filter_logits(logits, temperature, top_k, top_p)
    p = np.exp(z - z.max())
    p /= p.sum()
    return int(rng.choice(len(p), p=p))
