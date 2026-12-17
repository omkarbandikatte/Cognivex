"""Hybrid retrieval and diversification.

**Reciprocal Rank Fusion** (Cormack et al. 2009): score(d) = sum_r 1 / (k + rank_r(d)).
It uses only ranks, so BM25 scores (unbounded) and cosine scores ([-1, 1]) never need
calibrating against each other. k = 60 damps the dominance of the top rank.

**MMR** (Maximal Marginal Relevance): greedily pick argmax lambda * sim(q, d) -
(1 - lambda) * max_{s in selected} sim(d, s). It trades relevance for novelty, so five near-
duplicate chunks don't crowd out the second fact the answer needs.
"""

import numpy as np
from numpy.typing import NDArray


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


def mmr(
    query: NDArray[np.float64], candidates: NDArray[np.float64], k: int, lam: float = 0.7
) -> list[int]:
    """`query` and `candidates` must be L2-normalised. Returns indices into `candidates`."""
    rel = candidates @ query
    sim = candidates @ candidates.T
    selected: list[int] = []
    remaining = list(range(len(candidates)))
    while remaining and len(selected) < k:

        def score(i: int) -> float:
            redundancy = max((sim[i, j] for j in selected), default=0.0)
            return float(lam * rel[i] - (1 - lam) * redundancy)

        best = max(remaining, key=score)
        selected.append(best)
        remaining.remove(best)
    return selected
