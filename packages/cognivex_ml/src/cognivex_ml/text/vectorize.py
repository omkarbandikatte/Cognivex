"""Bag-of-words and TF-IDF.

TF-IDF weights a term by how often it appears in the document (tf), discounted by how many
documents contain it (idf). "the" appears everywhere and gets idf near 0; "invoice" is
distinctive. We use scikit-learn's smoothed variant, idf = ln((1 + N) / (1 + df)) + 1, then
L2-normalise each row so that the dot product of two rows is their cosine similarity.

Limitation: word order and meaning are ignored. "not good" and "good" share a feature, and
synonyms ("refund" vs "money back") don't overlap. Embeddings fix the second problem.
"""

from collections import Counter
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray

from cognivex_ml.text.tokenize import build_vocab, ngrams, word_tokens

FloatArray = NDArray[np.float64]


class TfidfVectorizer:
    def __init__(
        self,
        ngram_range: tuple[int, int] = (1, 1),
        min_df: int = 1,
        sublinear_tf: bool = False,
        tokenizer: Callable[[str], list[str]] = word_tokens,
    ) -> None:
        self.ngram_range, self.min_df, self.sublinear_tf = ngram_range, min_df, sublinear_tf
        self.tokenizer = tokenizer
        self.vocabulary_: dict[str, int] = {}
        self.idf_: FloatArray = np.zeros(0)

    def _terms(self, doc: str) -> list[str]:
        return list(ngrams(self.tokenizer(doc), *self.ngram_range))

    def fit(self, docs: Sequence[str]) -> "TfidfVectorizer":
        term_docs = [set(self._terms(d)) for d in docs]
        df: Counter[str] = Counter(t for terms in term_docs for t in terms)
        self.vocabulary_ = build_vocab([[t for t, c in df.items() if c >= self.min_df]])
        n = len(docs)
        dfv = np.array([df[t] for t in sorted(self.vocabulary_, key=self.vocabulary_.__getitem__)])
        self.idf_ = np.log((1 + n) / (1 + dfv)) + 1.0
        return self

    def transform(self, docs: Sequence[str]) -> FloatArray:
        X = np.zeros((len(docs), len(self.vocabulary_)))
        for i, d in enumerate(docs):
            for term, count in Counter(self._terms(d)).items():
                j = self.vocabulary_.get(term)
                if j is not None:
                    X[i, j] = 1 + np.log(count) if self.sublinear_tf else count
        X *= self.idf_
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        result: FloatArray = np.divide(X, norms, out=np.zeros_like(X), where=norms > 0)
        return result

    def fit_transform(self, docs: Sequence[str]) -> FloatArray:
        return self.fit(docs).transform(docs)

    def feature_names(self) -> list[str]:
        return sorted(self.vocabulary_, key=self.vocabulary_.__getitem__)
