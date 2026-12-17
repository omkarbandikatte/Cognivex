"""Okapi BM25: the lexical ranking function behind Elasticsearch/Lucene.

score(q, d) = sum_{t in q} IDF(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))
IDF(t) = ln(1 + (N - df + 0.5) / (df + 0.5))

* k1 (~1.2-2): term-frequency saturation. The 10th "refund" adds far less than the 1st.
* b (~0.75): length normalisation. Long documents aren't rewarded just for containing more words.
Strengths: exact terms, IDs and rare words ("HEL-0003"). Weakness: no synonyms ("money back").
Implemented with an inverted index, so a query only touches documents containing its terms.
"""

import math
from collections import Counter, defaultdict
from collections.abc import Callable

from cognivex_ml.text.tokenize import word_tokens


class BM25:
    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        tokenizer: Callable[[str], list[str]] = lambda s: word_tokens(s, drop_stopwords=True),
    ) -> None:
        self.k1, self.b, self.tokenizer = k1, b, tokenizer
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.doc_len: list[int] = []
        self.idf: dict[str, float] = {}

    def fit(self, docs: list[str]) -> "BM25":
        for i, d in enumerate(docs):
            toks = self.tokenizer(d)
            self.doc_len.append(len(toks))
            for term, tf in Counter(toks).items():
                self.postings[term].append((i, tf))
        n = len(docs)
        self.avgdl = sum(self.doc_len) / max(n, 1)
        self.idf = {
            t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()
        }
        return self

    def scores(self, query: str) -> dict[int, float]:
        out: dict[int, float] = defaultdict(float)
        for term in set(self.tokenizer(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for doc, tf in self.postings[term]:
                norm = self.k1 * (1 - self.b + self.b * self.doc_len[doc] / self.avgdl)
                out[doc] += idf * tf * (self.k1 + 1) / (tf + norm)
        return dict(out)

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        return sorted(self.scores(query).items(), key=lambda x: (-x[1], x[0]))[:k]
