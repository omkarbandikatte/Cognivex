import math

import numpy as np
import pytest

from cognivex_ml.retrieval import (
    BM25,
    FlatIndex,
    IVFIndex,
    fixed_chunks,
    markdown_sections,
    mmr,
    mrr,
    ndcg_at_k,
    normalise,
    recall_at_k,
    reciprocal_rank_fusion,
    recursive_chunks,
)

rng = np.random.default_rng(0)


def test_fixed_chunks_overlap() -> None:
    chunks = fixed_chunks("abcdefghij", size=4, overlap=2)
    assert chunks == ["abcd", "cdef", "efgh", "ghij"]
    with pytest.raises(ValueError):
        fixed_chunks("abc", 2, 2)


def test_recursive_chunks_respect_limits_and_boundaries() -> None:
    text = "First paragraph sentence one. Sentence two.\n\n" + "Second para. " * 30
    chunks = recursive_chunks(text, max_chars=120)
    assert all(len(c) <= 120 for c in chunks)
    assert chunks[0].startswith("First paragraph")
    assert all(c.endswith(".") for c in chunks)  # split on sentence boundaries, not mid-word
    joined = " ".join(chunks)
    assert joined.count("Second para.") == 30  # nothing lost


def test_markdown_sections_keep_heading_path() -> None:
    md = "# Returns\nintro\n## Damaged goods\nphoto needed\n## Late\nwait 5 days\n# Billing\npay"
    secs = markdown_sections(md)
    assert [s.path for s in secs] == [
        ["Returns"],
        ["Returns", "Damaged goods"],
        ["Returns", "Late"],
        ["Billing"],
    ]
    assert secs[1].text == "photo needed"


def test_bm25_hand_computed_and_ranking() -> None:
    docs = ["refund refund policy", "shipping policy", "gearbox warranty terms"]
    bm = BM25(k1=1.5, b=0.75).fit(docs)
    # "refund": df=1, N=3 -> idf = ln(1 + 2.5/1.5); doc0 tf=2, |d|=3, avgdl=(3+2+3)/3
    idf = math.log(1 + 2.5 / 1.5)
    norm = 1.5 * (1 - 0.75 + 0.75 * 3 / (8 / 3))
    assert bm.scores("refund")[0] == pytest.approx(idf * 2 * 2.5 / (2 + norm))
    assert bm.search("policy for refund")[0][0] == 0
    assert bm.search("unknown words") == []


def test_flat_index_exact_and_filtered() -> None:
    X = rng.normal(size=(100, 16))
    q = X[7] + 0.01 * rng.normal(size=16)
    idx = FlatIndex(X)
    assert idx.search(q, 3)[0][0] == 7
    allowed = np.ones(100, dtype=bool)
    allowed[7] = False
    assert 7 not in [i for i, _ in idx.search(q, 10, allowed)]
    assert idx.search(q, 5, np.zeros(100, dtype=bool)) == []


def test_ivf_recall_rises_with_probes() -> None:
    centers = rng.normal(size=(8, 16)) * 3
    X = np.vstack([c + rng.normal(size=(60, 16)) for c in centers])
    flat, ivf = FlatIndex(X), IVFIndex(X, n_lists=8, seed=0)
    queries = X[rng.choice(len(X), 40, replace=False)] + 0.1 * rng.normal(size=(40, 16))

    def recall(n_probe: int) -> float:
        hits = 0
        for q in queries:
            truth = {i for i, _ in flat.search(q, 10)}
            hits += len(truth & {i for i, _ in ivf.search(q, 10, n_probe)})
        return hits / (10 * len(queries))

    r1, r8 = recall(1), recall(8)
    assert r8 == pytest.approx(1.0)  # probing every cell is exact
    assert 0.5 < r1 <= r8


def test_rrf_and_mmr() -> None:
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]], k=60)
    assert [d for d, _ in fused][:2] == [1, 3]
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)
    q = normalise(np.array([1.0, 0.0]))
    cands = normalise(np.array([[1.0, 0.0], [0.99, 0.01], [0.6, 0.8]]))
    assert mmr(q, cands, k=2, lam=1.0) == [0, 1]  # pure relevance picks the near-duplicate
    assert mmr(q, cands, k=2, lam=0.3) == [0, 2]  # diversity swaps it out


def test_metrics() -> None:
    ranked = [[3, 1, 2], [5, 6, 7]]
    rel = [{1}, {9}]
    assert recall_at_k(ranked, rel, 1) == 0.0 and recall_at_k(ranked, rel, 2) == 0.5
    assert mrr(ranked, rel) == pytest.approx(0.25)
    assert ndcg_at_k([1, 2], {1: 1.0, 2: 1.0}, 2) == pytest.approx(1.0)
    assert ndcg_at_k([2, 1], {1: 3.0, 2: 1.0}, 2) < 1.0
