"""Word2vec skip-gram with negative sampling (SGNS), from scratch.

Idea (the distributional hypothesis): words in similar contexts have similar meanings. For
each (centre, context) pair inside a window, push their vectors together; for k random
"negative" words, push them apart:
    loss = -log s(u_ctx . v_c) - sum_k log s(-u_neg_k . v_c)
Negatives are drawn from unigram^0.75, which boosts rare words relative to their raw frequency.
Gradients (s = sigmoid):
    d/dv_c = (s(u_o.v_c) - 1) u_o + sum_k s(u_k.v_c) u_k
After training, cosine similarity between vectors reflects semantic relatedness.
"""

from collections import Counter

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def _sig(x: FloatArray) -> FloatArray:
    result: FloatArray = 0.5 * (1 + np.tanh(0.5 * x))  # stable sigmoid
    return result


class SkipGram:
    def __init__(
        self,
        dim: int = 32,
        window: int = 2,
        negatives: int = 5,
        lr: float = 0.05,
        epochs: int = 5,
        min_count: int = 1,
        seed: int = 0,
    ) -> None:
        self.dim, self.window, self.negatives, self.lr = dim, window, negatives, lr
        self.epochs, self.min_count = epochs, min_count
        self.rng = np.random.default_rng(seed)
        self.vocab: dict[str, int] = {}
        self.W_in: FloatArray = np.zeros((0, 0))
        self.W_out: FloatArray = np.zeros((0, 0))

    def fit(self, sentences: list[list[str]]) -> "SkipGram":
        counts = Counter(w for s in sentences for w in s)
        words = sorted(w for w, c in counts.items() if c >= self.min_count)
        self.vocab = {w: i for i, w in enumerate(words)}
        v = len(words)
        self.W_in = (self.rng.random((v, self.dim)) - 0.5) / self.dim
        self.W_out = np.zeros((v, self.dim))
        freq = np.array([counts[w] for w in words], dtype=np.float64) ** 0.75
        noise = freq / freq.sum()
        for _ in range(self.epochs):
            for sent in sentences:
                ids = [self.vocab[w] for w in sent if w in self.vocab]
                for pos, c in enumerate(ids):
                    lo, hi = max(0, pos - self.window), min(len(ids), pos + self.window + 1)
                    for o in ids[lo:pos] + ids[pos + 1 : hi]:
                        targets = np.concatenate(([o], self.rng.choice(v, self.negatives, p=noise)))
                        labels = np.zeros(len(targets))
                        labels[0] = 1.0
                        u = self.W_out[targets]
                        g = _sig(u @ self.W_in[c]) - labels  # (k+1,)
                        grad_c = g @ u
                        self.W_out[targets] -= self.lr * np.outer(g, self.W_in[c])
                        self.W_in[c] -= self.lr * grad_c
        return self

    def vector(self, word: str) -> FloatArray:
        vec: FloatArray = self.W_in[self.vocab[word]]
        return vec

    def most_similar(self, word: str, k: int = 5) -> list[tuple[str, float]]:
        norms = np.linalg.norm(self.W_in, axis=1) + 1e-12
        sims = (self.W_in @ self.vector(word)) / (norms * norms[self.vocab[word]])
        inv = {i: w for w, i in self.vocab.items()}
        order = [i for i in np.argsort(-sims) if inv[i] != word][:k]
        return [(inv[i], float(sims[i])) for i in order]
