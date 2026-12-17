"""Attention, masking and positional encodings in NumPy.

Scaled dot-product attention:  softmax(Q K^T / sqrt(d_k) + mask) V
* Each query scores every key by dot product. The sqrt(d_k) keeps score variance ~1, so the
  softmax doesn't saturate (which would kill gradients).
* The **causal mask** puts -inf above the diagonal: token t can't attend to future tokens. That
  is what lets a decoder be trained on all positions in parallel.
* **Multi-head**: split d_model into h heads that attend independently (different "relations"),
  then concatenate.

Positional information: attention is permutation-invariant, so position must be injected.
* Sinusoidal (original Transformer): fixed sin/cos at geometric frequencies, added to inputs.
* **RoPE** (Llama, etc.): rotate each (even, odd) pair of q/k dimensions by angle pos * theta_i.
  Then q_m . k_n depends only on (m - n), giving relative position for free.

KV cache: when generating token t, the keys and values of tokens < t don't change. Cache them,
and compute q/k/v only for the new token. That turns O(t^2) work per step into O(t).
"""

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def softmax(x: FloatArray, axis: int = -1) -> FloatArray:
    z = x - x.max(axis=axis, keepdims=True)
    e = np.exp(z)
    result: FloatArray = e / e.sum(axis=axis, keepdims=True)
    return result


def causal_mask(t: int) -> FloatArray:
    return np.triu(np.full((t, t), -np.inf), k=1)


def scaled_dot_product_attention(
    q: FloatArray, k: FloatArray, v: FloatArray, mask: FloatArray | None = None
) -> tuple[FloatArray, FloatArray]:
    scores = q @ np.swapaxes(k, -1, -2) / np.sqrt(q.shape[-1])
    if mask is not None:
        scores = scores + mask
    weights = softmax(scores)
    return weights @ v, weights


def sinusoidal_positions(t: int, d: int) -> FloatArray:
    pos = np.arange(t)[:, None]
    i = np.arange(0, d, 2)[None, :]
    angles = pos / (10_000 ** (i / d))
    pe = np.zeros((t, d))
    pe[:, 0::2], pe[:, 1::2] = np.sin(angles), np.cos(angles)
    return pe


def rope(
    x: FloatArray, positions: NDArray[np.int64] | None = None, base: float = 10_000.0
) -> FloatArray:
    """Rotary embedding over the last dim of x (..., t, d), with d even."""
    t, d = x.shape[-2], x.shape[-1]
    pos = np.arange(t) if positions is None else positions
    theta = base ** (-np.arange(0, d, 2) / d)
    ang = pos[:, None] * theta[None, :]
    cos, sin = np.cos(ang), np.sin(ang)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


class MultiHeadSelfAttention:
    """Causal multi-head self-attention with an optional KV cache (inference only)."""

    def __init__(self, d_model: int, n_heads: int, seed: int = 0, use_rope: bool = True) -> None:
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        rng = np.random.default_rng(seed)
        s = 1 / np.sqrt(d_model)
        self.Wq, self.Wk, self.Wv, self.Wo = (
            rng.normal(0, s, (d_model, d_model)) for _ in range(4)
        )
        self.h, self.dh, self.use_rope = n_heads, d_model // n_heads, use_rope
        self.cache_k: FloatArray | None = None
        self.cache_v: FloatArray | None = None

    def _split(self, x: FloatArray) -> FloatArray:  # (t, d) -> (h, t, dh)
        return x.reshape(x.shape[0], self.h, self.dh).transpose(1, 0, 2)

    def __call__(self, x: FloatArray, use_cache: bool = False) -> FloatArray:
        t = x.shape[0]
        start = 0 if not use_cache or self.cache_k is None else self.cache_k.shape[1]
        q, k, v = (self._split(x @ W) for W in (self.Wq, self.Wk, self.Wv))
        if self.use_rope:
            pos = np.arange(start, start + t)
            q, k = rope(q, pos), rope(k, pos)
        if use_cache:
            if self.cache_k is not None and self.cache_v is not None:
                k = np.concatenate([self.cache_k, k], axis=1)
                v = np.concatenate([self.cache_v, v], axis=1)
            self.cache_k, self.cache_v = k, v
        total = k.shape[1]
        # Query i (absolute position start + i) may see keys 0..start + i.
        mask = np.where(np.arange(total)[None, :] > (start + np.arange(t))[:, None], -np.inf, 0.0)
        out, _ = scaled_dot_product_attention(q, k, v, mask)
        result: FloatArray = out.transpose(1, 0, 2).reshape(t, -1) @ self.Wo
        return result

    def reset_cache(self) -> None:
        self.cache_k = self.cache_v = None
