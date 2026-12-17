"""Retrieval evaluation.

* recall@k: did any relevant item appear in the top k? (Averaged over queries; with one relevant
  item per query this is the "hit rate".)
* MRR: mean of 1 / rank of the first relevant item. It rewards putting the answer first.
* nDCG@k: graded relevance with log2 position discount, normalised by the ideal ordering.
Retrieval metrics come before generation metrics: if the right chunk isn't retrieved, no prompt
can make the answer faithful.
"""

import math
from collections.abc import Sequence


def recall_at_k(ranked: Sequence[Sequence[int]], relevant: Sequence[set[int]], k: int) -> float:
    hits = [
        len(set(r[:k]) & rel) / len(rel) for r, rel in zip(ranked, relevant, strict=True) if rel
    ]
    return sum(hits) / len(hits) if hits else 0.0


def mrr(ranked: Sequence[Sequence[int]], relevant: Sequence[set[int]]) -> float:
    total = 0.0
    for r, rel in zip(ranked, relevant, strict=True):
        total += next((1.0 / i for i, d in enumerate(r, start=1) if d in rel), 0.0)
    return total / len(ranked) if ranked else 0.0


def ndcg_at_k(ranked: Sequence[int], gains: dict[int, float], k: int) -> float:
    dcg = sum(gains.get(d, 0.0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(gains.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0
