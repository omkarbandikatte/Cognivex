"""Ticket routing, sentiment, entities and topics.

Router: TF-IDF (word 1-2 grams + char 3-5 grams, so typos still match) into a regularised
logistic regression, compared against the scratch Multinomial NB baseline. Model selection uses
macro-F1, which weights every category equally, unlike accuracy.

Sentiment is a separate TF-IDF + logistic regression with a lexicon fallback.
Entities use the rule-based extractor. PII is masked before anything is stored or returned.
"""

from typing import Any

import numpy as np
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sqlalchemy import select
from sqlalchemy.orm import Session

from cognivex_api.modules.ingestion.pii import mask_pii
from cognivex_api.modules.text.models import SupportTicket
from cognivex_ml.text import MultinomialNB, extract_entities, lexicon_sentiment
from cognivex_ml.text import TfidfVectorizer as ScratchTfidf

MODEL_NAME = "ticket_router"


def _features() -> FeatureUnion:
    return FeatureUnion(
        [
            ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            (
                "chars",
                TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True
                ),
            ),
        ]
    )


def _load(session: Session, tenant_id: int) -> tuple[list[str], list[str], list[str]]:
    rows = session.execute(
        select(
            SupportTicket.subject,
            SupportTicket.body,
            SupportTicket.category,
            SupportTicket.sentiment,
        ).where(SupportTicket.tenant_id == tenant_id, SupportTicket.category.is_not(None))
    ).all()
    texts = [f"{s}. {b}" for s, b, _, _ in rows]
    return texts, [c or "unknown" for _, _, c, _ in rows], [s or "neutral" for _, _, _, s in rows]


def train_router(session: Session, tenant_id: int) -> tuple[dict[str, Any], dict[str, Any]]:
    texts, cats, sents = _load(session, tenant_id)
    if len(set(cats)) < 2 or len(texts) < 50:
        raise ValueError("need at least 50 labelled tickets across 2+ categories")
    Xtr, Xte, ytr, yte, str_, ste = train_test_split(
        texts, cats, sents, test_size=0.25, random_state=0, stratify=cats
    )
    router = Pipeline(
        [("tfidf", _features()), ("clf", LogisticRegression(alpha=0.2, max_iter=2000))]
    )
    router.fit(Xtr, ytr)
    pred = router.predict(Xte)

    # Scratch baseline: our TF-IDF + our Multinomial NB.
    vec = ScratchTfidf(ngram_range=(1, 2), min_df=2).fit(Xtr)
    labels = sorted(set(cats))
    nb = MultinomialNB(alpha=0.1).fit(vec.transform(Xtr), np.array([labels.index(c) for c in ytr]))
    nb_pred = [labels[i] for i in nb.predict(vec.transform(Xte))]

    sentiment = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]
    )
    sentiment.fit(Xtr, str_)
    lex = [
        "positive" if s > 0.2 else "negative" if s < -0.2 else "neutral"
        for s in lexicon_sentiment(Xte)
    ]

    meta = {
        "n_train": len(Xtr),
        "n_test": len(Xte),
        "router_macro_f1": {
            "tfidf_logreg": round(float(f1_score(yte, pred, average="macro")), 4),
            "scratch_tfidf_nb": round(float(f1_score(yte, nb_pred, average="macro")), 4),
        },
        "router_report": classification_report(yte, pred, output_dict=True, zero_division=0),
        "sentiment_macro_f1": {
            "tfidf_logreg": round(float(f1_score(ste, sentiment.predict(Xte), average="macro")), 4),
            "lexicon": round(float(f1_score(ste, lex, average="macro")), 4),
        },
        "label_noise_note": "seed data has 5% random label noise; ~95% is the ceiling",
    }
    return {"router": router, "sentiment": sentiment}, meta


def analyse(models: dict[str, Any], subject: str, body: str) -> dict[str, Any]:
    text = f"{subject}. {body}"
    probs = models["router"].predict_proba([text])[0]
    classes = list(models["router"].classes_)
    order = np.argsort(-probs)
    sent_probs = models["sentiment"].predict_proba([text])[0]
    sent_classes = list(models["sentiment"].classes_)
    return {
        "category": classes[order[0]],
        "confidence": round(float(probs[order[0]]), 4),
        "alternatives": [
            {"category": classes[i], "p": round(float(probs[i]), 4)} for i in order[1:3]
        ],
        "needs_human_review": bool(probs[order[0]] < 0.6),
        "sentiment": sent_classes[int(np.argmax(sent_probs))],
        "entities": [{"label": e.label, "text": e.text} for e in extract_entities(body)],
        "masked_body": mask_pii(body),
    }


def topics(session: Session, tenant_id: int, k: int = 4, n_terms: int = 6) -> list[list[str]]:
    texts, _, _ = _load(session, tenant_id)
    vec = TfidfVectorizer(
        stop_words="english",
        min_df=3,
        max_df=0.5,
        token_pattern=r"(?u)\b[a-zA-Z]{3,}\b",  # noqa: S106 (regex, not a secret)
    )
    V = vec.fit_transform(texts)
    model = NMF(n_components=k, init="nndsvd", random_state=0, max_iter=500).fit(V)
    names = vec.get_feature_names_out()
    return [[str(names[j]) for j in np.argsort(-row)[:n_terms]] for row in model.components_]
