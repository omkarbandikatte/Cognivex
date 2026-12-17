"""Dense vector search: exact (flat) and approximate (IVF).

Flat: cosine = dot product of L2-normalised vectors. One matrix-vector product, O(N d) per
query. Exact, and fine up to ~1e5-1e6 vectors.

IVF (inverted file): k-means the vectors into `n_lists` cells; at query time scan only the
`n_probe` cells whose centroids are nearest. Cost ~ O(n_probe / n_lists * N d). The trade-off is
recall: a true neighbour sitting in an unprobed cell is missed, so measure recall@k against the
flat index. HNSW (pgvector, Qdrant) is the graph-based alternative with better recall/latency
at the price of memory and slower builds.
"""

import numpy as np
from numpy.typing import NDArray

from cognivex_ml.classical.unsupervised import KMeans

FloatArray = NDArray[np.float64]


def normalise(X: FloatArray) -> FloatArray:
    n = np.linalg.norm(X, axis=-1, keepdims=True)
    result: FloatArray = X / np.where(n == 0, 1.0, n)
    return result


class FlatIndex:
    def __init__(self, vectors: FloatArray) -> None:
        self.X = normalise(np.asarray(vectors, dtype=np.float64))

    def search(
        self, q: FloatArray, k: int = 10, allowed: NDArray[np.bool_] | None = None
    ) -> list[tuple[int, float]]:
        sims = self.X @ normalise(np.asarray(q, dtype=np.float64))
        if allowed is not None:  # pre-filter: forbidden rows can never be returned
            sims = np.where(allowed, sims, -np.inf)
        k = min(k, int(np.isfinite(sims).sum()))
        top = np.argpartition(-sims, k - 1)[:k] if k else np.array([], dtype=int)
        top = top[np.argsort(-sims[top], kind="stable")]
        return [(int(i), float(sims[i])) for i in top]


class IVFIndex:
    def __init__(self, vectors: FloatArray, n_lists: int = 8, seed: int = 0) -> None:
        self.X = normalise(np.asarray(vectors, dtype=np.float64))
        km = KMeans(k=n_lists, seed=seed).fit(self.X)
        self.centroids = normalise(km.centroids_)
        assign = km.predict(self.X)
        self.lists = [np.flatnonzero(assign == c) for c in range(n_lists)]

    def search(self, q: FloatArray, k: int = 10, n_probe: int = 2) -> list[tuple[int, float]]:
        qn = normalise(np.asarray(q, dtype=np.float64))
        cells = np.argsort(-(self.centroids @ qn))[:n_probe]
        cand = (
            np.concatenate([self.lists[c] for c in cells])
            if len(cells)
            else np.array([], dtype=int)
        )
        if not len(cand):
            return []
        sims = self.X[cand] @ qn
        order = np.argsort(-sims, kind="stable")[:k]
        return [(int(cand[i]), float(sims[i])) for i in order]
