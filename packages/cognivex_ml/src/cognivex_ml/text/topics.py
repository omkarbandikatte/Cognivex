"""Topic modelling with NMF (non-negative matrix factorisation), from scratch.

Factor the documents x terms TF-IDF matrix V ~ W H with W, H >= 0. Each row of H is a "topic"
(a weighting over terms), and each row of W says how much of each topic a document contains.
Non-negativity makes the parts additive and interpretable. Lee & Seung multiplicative updates
keep the factors non-negative and never increase ||V - WH||^2:
    H <- H * (W^T V) / (W^T W H)        W <- W * (V H^T) / (W H H^T)
LDA is the probabilistic alternative (documents are mixtures of topic distributions).
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


class NMF:
    def __init__(self, k: int, iters: int = 300, seed: int = 0) -> None:
        self.k, self.iters, self.seed = k, iters, seed
        self.W_: FloatArray = np.zeros((0, 0))
        self.H_: FloatArray = np.zeros((0, 0))
        self.errors_: list[float] = []

    def fit(self, V: ArrayLike) -> "NMF":
        Va = np.asarray(V, dtype=np.float64)
        rng = np.random.default_rng(self.seed)
        scale = np.sqrt(Va.mean() / self.k)
        W = rng.random((Va.shape[0], self.k)) * scale
        H = rng.random((self.k, Va.shape[1])) * scale
        eps = 1e-10
        for _ in range(self.iters):
            H *= (W.T @ Va) / (W.T @ W @ H + eps)
            W *= (Va @ H.T) / (W @ H @ H.T + eps)
            self.errors_.append(float(np.linalg.norm(Va - W @ H)))
        self.W_, self.H_ = W, H
        return self

    def top_terms(self, feature_names: list[str], n: int = 8) -> list[list[str]]:
        return [[feature_names[j] for j in np.argsort(-row)[:n]] for row in self.H_]
