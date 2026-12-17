import numpy as np
import pytest
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer as SKTfidf
from sklearn.naive_bayes import MultinomialNB as SklearnNB

from cognivex_ml.text import (
    NMF,
    MultinomialNB,
    SkipGram,
    TfidfVectorizer,
    char_ngrams,
    entity_prf,
    extract_entities,
    lexicon_sentiment,
    word_tokens,
)

DOCS = [
    "the invoice was charged twice",
    "refund the duplicate invoice charge",
    "the delivery is late again",
    "parcel delivery delayed by courier",
    "the gearbox arrived broken",
    "broken bearing in the delivery",
]


def test_tokenize() -> None:
    assert word_tokens("Hello, it's BROKEN!") == ["hello", "it's", "broken"]
    assert word_tokens("Hello the gearbox", drop_stopwords=True) == ["gearbox"]
    assert char_ngrams("ab", 3) == [" ab", "ab "]


def test_tfidf_matches_sklearn() -> None:
    ours = TfidfVectorizer(ngram_range=(1, 2)).fit(DOCS)
    ref = SKTfidf(ngram_range=(1, 2), token_pattern=r"[a-z0-9]+(?:['-][a-z0-9]+)*").fit(DOCS)  # noqa: S106
    assert ours.feature_names() == list(ref.get_feature_names_out())
    np.testing.assert_allclose(ours.transform(DOCS), ref.transform(DOCS).toarray(), atol=1e-12)
    unseen = ours.transform(["completely unknown words"])
    assert not unseen.any()


def test_multinomial_nb_matches_sklearn() -> None:
    cv = CountVectorizer().fit(DOCS)
    X = cv.transform(DOCS).toarray()
    y = np.array([0, 0, 1, 1, 2, 2])
    ours, ref = MultinomialNB(alpha=1.0).fit(X, y), SklearnNB(alpha=1.0).fit(X, y)
    np.testing.assert_allclose(ours.feature_log_prob_, ref.feature_log_prob_)
    np.testing.assert_allclose(ours.predict_proba(X), ref.predict_proba(X))


def test_lexicon_sentiment_handles_negation() -> None:
    pos, neg, negated, neutral = lexicon_sentiment(
        ["great, thanks!", "terrible and broken", "not good at all", "order 123"]
    )
    assert pos > 0 > neg
    assert negated < 0
    assert neutral == 0


def test_skipgram_learns_cooccurrence() -> None:
    rng = np.random.default_rng(0)
    animals, tools = ["cat", "dog", "cow"], ["hammer", "wrench", "drill"]
    sents = []
    for _ in range(300):
        sents.append(["the", str(rng.choice(animals)), "eats", "grass", "and", "sleeps"])
        sents.append(["use", "the", str(rng.choice(tools)), "to", "fix", "metal"])
    sg = SkipGram(dim=16, window=2, epochs=3, seed=0).fit(sents)
    near = [w for w, _ in sg.most_similar("cat", 3)]
    assert len(set(near) & {"dog", "cow", "eats"}) >= 2

    def cos(a: np.ndarray, b: np.ndarray) -> float:
        return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))

    assert cos(sg.vector("cat"), sg.vector("dog")) > cos(sg.vector("cat"), sg.vector("hammer"))


def test_nmf_finds_topics_and_decreases_error() -> None:
    vec = TfidfVectorizer().fit(DOCS * 3)
    model = NMF(k=3, iters=400, seed=1).fit(vec.transform(DOCS * 3))
    assert all(a >= b - 1e-9 for a, b in zip(model.errors_, model.errors_[1:], strict=False))
    topics = [set(t[:3]) for t in model.top_terms(vec.feature_names(), 4)]
    assert any("invoice" in t for t in topics)
    assert any("delivery" in t for t in topics)
    assert (model.W_ >= 0).all() and (model.H_ >= 0).all()


def test_ner_and_entity_level_scoring() -> None:
    text = "Order EXT-1042 for HEL-0007 cost $1,250.00 on 2025-03-14, ref 12/03/2025."
    ents = extract_entities(text)
    assert [(e.label, e.text) for e in ents] == [
        ("ORDER_REF", "EXT-1042"),
        ("SKU", "HEL-0007"),
        ("MONEY", "$1,250.00"),
        ("DATE", "2025-03-14"),
        ("DATE", "12/03/2025"),
    ]
    gold = [{(0, 5, "SKU"), (10, 14, "DATE")}]
    pred = [{(0, 5, "SKU"), (10, 13, "DATE")}]  # boundary off by one -> counts as wrong
    assert entity_prf(gold, pred) == pytest.approx((0.5, 0.5, 0.5))
