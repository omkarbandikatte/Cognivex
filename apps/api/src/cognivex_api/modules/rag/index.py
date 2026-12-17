"""Per-tenant hybrid retrieval index.

Lexical: scratch BM25. Dense: LSA embeddings (TF-IDF word + char n-grams, then truncated SVD to
`dim` dimensions). LSA is a classical, CPU-only, download-free embedder that captures
co-occurrence ("refund" ~ "money back" once they co-occur). Production systems swap in a
sentence-embedding model (e5, bge) behind the same `embed` call and store vectors in pgvector
with an HNSW index. The retrieval pipeline doesn't change.

Permissions: the role filter is applied **before** ranking (pre-filtering). Post-filtering
(retrieve top-k, then drop forbidden chunks) returns fewer than k results and, worse, lets
forbidden content influence scores, caches and logs.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline

from cognivex_api.core.security import Role
from cognivex_ml.retrieval import BM25, FlatIndex, normalise, reciprocal_rank_fusion

Mode = Literal["bm25", "dense", "hybrid"]


@dataclass(frozen=True)
class ChunkRecord:
    id: int
    document_id: int
    title: str
    heading: str
    text: str
    min_role: Role


@dataclass(frozen=True)
class Hit:
    chunk: ChunkRecord
    score: float
    lexical: float
    dense: float


class HybridIndex:
    def __init__(self, chunks: list[ChunkRecord], dim: int = 64) -> None:
        if not chunks:
            raise ValueError("no chunks to index")
        self.chunks = chunks
        texts = [f"{c.title}. {c.heading}. {c.text}" for c in chunks]
        self.bm25 = BM25().fit(texts)
        dim = max(2, min(dim, len(chunks) - 1))
        self.embedder = Pipeline(
            [
                (
                    "tfidf",
                    FeatureUnion(
                        [
                            (
                                "w",
                                TfidfVectorizer(
                                    ngram_range=(1, 2), sublinear_tf=True, stop_words="english"
                                ),
                            ),
                            (
                                "c",
                                TfidfVectorizer(
                                    analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True
                                ),
                            ),
                        ]
                    ),
                ),
                ("svd", TruncatedSVD(n_components=dim, random_state=0)),
            ]
        ).fit(texts)
        self.vectors = self.embed(texts)
        self.flat = FlatIndex(self.vectors)
        self.rank = np.array([c.min_role.rank for c in chunks])

    def embed(self, texts: list[str]) -> NDArray[np.float64]:
        return normalise(np.asarray(self.embedder.transform(texts), dtype=np.float64))

    def coverage(self, query: str) -> float:
        """Share of the query's TF-IDF norm that survives projection onto the corpus subspace.

        Cosine similarity is a poor out-of-domain signal for LSA: vectors are anisotropic, so even
        gibberish can score 0.98 against some chunk. Coverage asks a different question: how much
        of this query does the corpus vocabulary/topic space explain at all?
        """
        tfidf, svd = self.embedder.named_steps["tfidf"], self.embedder.named_steps["svd"]
        x = tfidf.transform([query])
        norm = float(np.sqrt(x.multiply(x).sum()))
        return float(np.linalg.norm(svd.transform(x)) / norm) if norm else 0.0

    def search(
        self, query: str, role: Role, k: int = 5, mode: Mode = "hybrid", pool: int = 20
    ) -> list[Hit]:
        allowed = self.rank <= role.rank  # pre-filter
        lex = {i: s for i, s in self.bm25.scores(query).items() if allowed[i]}
        q = self.embed([query])[0]
        dense = dict(self.flat.search(q, pool, allowed))
        lex_rank = [i for i, _ in sorted(lex.items(), key=lambda x: (-x[1], x[0]))[:pool]]
        dense_rank = list(dense)
        if mode == "bm25":
            ranked = [(i, lex[i]) for i in lex_rank]
        elif mode == "dense":
            ranked = [(i, dense[i]) for i in dense_rank]
        else:
            ranked = reciprocal_rank_fusion([lex_rank, dense_rank])
        sims = self.vectors @ q
        return [
            Hit(self.chunks[i], round(s, 6), round(lex.get(i, 0.0), 4), round(float(sims[i]), 4))
            for i, s in ranked[:k]
        ]
