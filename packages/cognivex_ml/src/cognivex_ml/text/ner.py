"""Rule-based named-entity recognition for Cognivex's domain, plus entity-level evaluation.

Domain entities (SKUs, order references, money, dates) have strict formats, so precise
patterns beat a generic statistical model and need no training data. General entities (people,
organisations) need a learned model, such as a BERT token classifier with BIO tags.

Evaluation is at the **entity level**: a prediction counts only if both the span and the label
match exactly. Partial overlaps are errors.
"""

import re
from dataclasses import dataclass

PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ORDER_REF", re.compile(r"\b(?:EXT|ORD|FATFINGER)-\d{1,8}\b")),
    ("SKU", re.compile(r"\b[A-Z]{3}-\d{4}\b")),
    (
        "MONEY",
        re.compile(r"(?:[$£€]\s?\d[\d,]*(?:\.\d{2})?|\b\d[\d,]*(?:\.\d{2})?\s?(?:USD|GBP|EUR)\b)"),
    ),
    ("DATE", re.compile(r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4})\b")),
]


@dataclass(frozen=True, order=True)
class Entity:
    start: int
    end: int
    label: str
    text: str


def extract_entities(text: str) -> list[Entity]:
    found: list[Entity] = []
    taken: list[tuple[int, int]] = []
    for label, pattern in PATTERNS:  # earlier patterns win overlapping spans
        for m in pattern.finditer(text):
            if any(m.start() < e and s < m.end() for s, e in taken):
                continue
            taken.append((m.start(), m.end()))
            found.append(Entity(m.start(), m.end(), label, m.group()))
    return sorted(found)


def entity_prf(
    gold: list[set[tuple[int, int, str]]], pred: list[set[tuple[int, int, str]]]
) -> tuple[float, float, float]:
    tp = sum(len(g & p) for g, p in zip(gold, pred, strict=True))
    n_pred = sum(len(p) for p in pred)
    n_gold = sum(len(g) for g in gold)
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_gold if n_gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1
