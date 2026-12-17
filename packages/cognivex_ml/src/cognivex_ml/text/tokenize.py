"""Text normalisation and tokenisation.

Tokenisation decides what the model can "see". Word-level tokens are interpretable but explode
the vocabulary (every typo is a new word). Character n-grams are robust to typos. Subword
tokenisers (BPE, Phase 06) sit in between and are what LLMs use.
"""

import re
from collections.abc import Iterable, Iterator

TOKEN = re.compile(r"[a-z0-9]+(?:['-][a-z0-9]+)*")

STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "if",
        "of",
        "to",
        "in",
        "on",
        "at",
        "for",
        "with",
        "from",
        "by",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "it",
        "this",
        "that",
        "these",
        "those",
        "i",
        "we",
        "you",
        "he",
        "she",
        "they",
        "me",
        "my",
        "our",
        "your",
        "his",
        "her",
        "their",
        "its",
        "as",
        "so",
        "not",
        "no",
        "do",
        "does",
        "did",
        "have",
        "has",
        "had",
        "will",
        "would",
        "can",
        "could",
        "should",
        "please",
        "hi",
        "hello",
        "thanks",
        "thank",
        "regards",
    ]
)


def normalise(text: str) -> str:
    return text.lower().replace("\u2019", "'")


def word_tokens(text: str, drop_stopwords: bool = False) -> list[str]:
    toks = TOKEN.findall(normalise(text))
    return [t for t in toks if t not in STOPWORDS] if drop_stopwords else toks


def ngrams(tokens: list[str], n_min: int = 1, n_max: int = 2) -> Iterator[str]:
    for n in range(n_min, n_max + 1):
        for i in range(len(tokens) - n + 1):
            yield " ".join(tokens[i : i + n])


def char_ngrams(text: str, n: int = 3) -> list[str]:
    padded = f" {normalise(text)} "
    return [padded[i : i + n] for i in range(len(padded) - n + 1)]


def build_vocab(docs: Iterable[list[str]], min_count: int = 1) -> dict[str, int]:
    counts: dict[str, int] = {}
    for doc in docs:
        for tok in doc:
            counts[tok] = counts.get(tok, 0) + 1
    kept = sorted(t for t, c in counts.items() if c >= min_count)
    return {t: i for i, t in enumerate(kept)}
