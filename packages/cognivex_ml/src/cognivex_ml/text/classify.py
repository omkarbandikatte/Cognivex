"""Multinomial Naive Bayes and a lexicon sentiment baseline.

Multinomial NB models a document as words drawn independently from a class-specific
distribution:
    log P(c | d) = log P(c) + sum_w count(w, d) * log P(w | c)
    P(w | c) = (count(w, c) + alpha) / (total(c) + alpha * |V|)     (Laplace smoothing)
Without smoothing, a single unseen word makes P(w|c) = 0 and wipes out the whole class.
It's fast, strong on short texts and an excellent baseline.
"""

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from cognivex_ml.text.tokenize import word_tokens

FloatArray = NDArray[np.float64]


class MultinomialNB:
    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self.classes_: NDArray[np.int64] = np.zeros(0, dtype=np.int64)
        self.feature_log_prob_: FloatArray = np.zeros(0)
        self.class_log_prior_: FloatArray = np.zeros(0)

    def fit(self, X: ArrayLike, y: ArrayLike) -> "MultinomialNB":
        Xa, ya = np.asarray(X, dtype=np.float64), np.asarray(y)
        self.classes_ = np.unique(ya)
        counts = np.array([Xa[ya == c].sum(0) for c in self.classes_]) + self.alpha
        self.feature_log_prob_ = np.log(counts / counts.sum(1, keepdims=True))
        self.class_log_prior_ = np.log(np.array([np.mean(ya == c) for c in self.classes_]))
        return self

    def joint_log_likelihood(self, X: ArrayLike) -> FloatArray:
        result: FloatArray = (
            np.asarray(X, dtype=np.float64) @ self.feature_log_prob_.T + self.class_log_prior_
        )
        return result

    def predict(self, X: ArrayLike) -> NDArray[np.int64]:
        result: NDArray[np.int64] = self.classes_[self.joint_log_likelihood(X).argmax(1)]
        return result

    def predict_proba(self, X: ArrayLike) -> FloatArray:
        jll = self.joint_log_likelihood(X)
        jll -= jll.max(1, keepdims=True)
        p = np.exp(jll)
        result: FloatArray = p / p.sum(1, keepdims=True)
        return result


POSITIVE = frozenset(
    [
        "great",
        "thanks",
        "excellent",
        "quick",
        "happy",
        "perfect",
        "resolved",
        "love",
        "good",
        "helpful",
        "fast",
    ]
)
NEGATIVE = frozenset(
    [
        "broken",
        "damaged",
        "late",
        "angry",
        "terrible",
        "worst",
        "refund",
        "cancel",
        "faulty",
        "missing",
        "wrong",
        "delay",
        "disappointed",
        "unacceptable",
        "failed",
        "poor",
        "issue",
        "problem",
        "defective",
    ]
)
NEGATORS = frozenset({"not", "no", "never", "n't", "without"})


def lexicon_sentiment(texts: Sequence[str]) -> list[float]:
    """Score in [-1, 1]. A negator flips the next sentiment word ("not good" counts as negative)."""
    scores = []
    for text in texts:
        toks = word_tokens(text)
        s, hits = 0.0, 0
        for i, t in enumerate(toks):
            polarity = 1.0 if t in POSITIVE else -1.0 if t in NEGATIVE else 0.0
            if polarity and i > 0 and toks[i - 1] in NEGATORS:
                polarity = -polarity
            if polarity:
                s += polarity
                hits += 1
        scores.append(s / hits if hits else 0.0)
    return scores
