"""Ingestion, retrieval, grounded answering with citations, and retrieval evaluation."""

import re
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from cognivex_api.core.security import Principal, Role
from cognivex_api.modules.genai.gateway import Gateway, GatewayResult
from cognivex_api.modules.genai.prompts import SYSTEM_GUARD, wrap_untrusted
from cognivex_api.modules.genai.types import Message
from cognivex_api.modules.rag.corpus import GOLDEN
from cognivex_api.modules.rag.index import ChunkRecord, Hit, HybridIndex, Mode
from cognivex_api.modules.rag.models import KBChunk, KBDocument
from cognivex_api.modules.security import injection
from cognivex_ml.retrieval import markdown_sections, mrr, recall_at_k, recursive_chunks

MIN_DENSE = 0.15  # per-hit pruning of weak dense-only matches
# Abstain when nothing matches lexically AND the corpus explains < 15% of the query. Measured on
# the seed corpus: in-domain questions 0.171-0.472, out-of-domain 0.041-0.166. The margin is thin,
# so this is a heuristic. Production calibrates it on labelled in/out-of-domain queries.
MIN_COVERAGE = 0.15


def ingest(
    session: Session,
    tenant_id: int,
    title: str,
    markdown: str,
    min_role: Role = Role.VIEWER,
    source: str = "upload",
    max_chars: int = 400,
) -> KBDocument:
    doc = KBDocument(
        tenant_id=tenant_id, title=title, source=source, min_role=min_role.value, content=markdown
    )
    session.add(doc)
    session.flush()
    idx = 0
    for sec in markdown_sections(markdown) or []:
        heading = " > ".join(sec.path[1:] or sec.path)
        for piece in recursive_chunks(sec.text, max_chars=max_chars):
            session.add(
                KBChunk(
                    document_id=doc.id,
                    tenant_id=tenant_id,
                    idx=idx,
                    heading=heading,
                    text=piece,
                    min_role=min_role.value,
                )
            )
            idx += 1
    if idx == 0:
        for piece in recursive_chunks(markdown, max_chars=max_chars):
            session.add(
                KBChunk(
                    document_id=doc.id,
                    tenant_id=tenant_id,
                    idx=idx,
                    heading="",
                    text=piece,
                    min_role=min_role.value,
                )
            )
            idx += 1
    session.flush()
    return doc


def index_version(session: Session, tenant_id: int) -> tuple[int, int]:
    n, top = session.execute(
        select(func.count(KBChunk.id), func.coalesce(func.max(KBChunk.id), 0)).where(
            KBChunk.tenant_id == tenant_id
        )
    ).one()
    return int(n), int(top)


def build_index(session: Session, tenant_id: int) -> HybridIndex:
    rows = session.execute(
        select(KBChunk, KBDocument.title)
        .join(KBDocument, KBDocument.id == KBChunk.document_id)
        .where(KBChunk.tenant_id == tenant_id)
        .order_by(KBChunk.id)
    ).all()
    return HybridIndex(
        [ChunkRecord(c.id, c.document_id, t, c.heading, c.text, Role(c.min_role)) for c, t in rows]
    )


class IndexCache:
    """Rebuild a tenant's index only when its chunks change (count or max id moved)."""

    def __init__(self) -> None:
        self._items: dict[int, tuple[tuple[int, int], HybridIndex]] = {}

    def get(self, session: Session, tenant_id: int) -> HybridIndex:
        version = index_version(session, tenant_id)
        cached = self._items.get(tenant_id)
        if cached is None or cached[0] != version:
            cached = (version, build_index(session, tenant_id))
            self._items[tenant_id] = cached
        return cached[1]


CITATION = re.compile(r"\[(\d+)\]")


def invalid_citations(answer: str, n_sources: int) -> list[int]:
    return sorted({int(n) for n in CITATION.findall(answer) if not 1 <= int(n) <= n_sources})


def build_prompt(question: str, hits: list[Hit]) -> list[Message]:
    sources = "\n\n".join(
        f"[{i}] {h.chunk.title} > {h.chunk.heading}: {h.chunk.text}" for i, h in enumerate(hits, 1)
    )
    return [
        Message(
            "system",
            SYSTEM_GUARD + " Answer only from the sources. Cite them like [1]. "
            "If the sources don't contain the answer, say you don't know.",
        ),
        Message("user", f"Question: {question}\n\nSources:\n" + wrap_untrusted(sources)),
    ]


def answer(
    gateway: Gateway,
    index: HybridIndex,
    principal: Principal,
    question: str,
    k: int = 4,
    mode: Mode = "hybrid",
) -> tuple[dict[str, Any], GatewayResult | None]:
    hits = index.search(question, principal.role, k=k, mode=mode)
    coverage = index.coverage(question)
    has_lexical = any(h.lexical > 0 for h in hits)
    grounded = [h for h in hits if h.lexical > 0 or h.dense >= MIN_DENSE]
    # Indirect prompt injection: a retrieved chunk carrying instructions never reaches the
    # model. Reported back so an admin can clean the source document.
    blocked = [h for h in grounded if injection.scan(h.chunk.text)["injection"]]
    grounded = [h for h in grounded if h not in blocked]
    blocked_sources = [
        {"document_id": h.chunk.document_id, "title": h.chunk.title, "chunk_id": h.chunk.id}
        for h in blocked
    ]
    if not grounded or (not has_lexical and coverage < MIN_COVERAGE):
        return {
            "answer": "I don't know: no permitted source covers this question.",
            "citations": [],
            "abstained": True,
            "blocked_sources": blocked_sources,
        }, None
    result = gateway.complete("rag", build_prompt(question, grounded), max_tokens=200)
    text = result.completion.text
    citations = [
        {
            "n": i,
            "document_id": h.chunk.document_id,
            "title": h.chunk.title,
            "heading": h.chunk.heading,
            "chunk_id": h.chunk.id,
            "score": h.score,
            "snippet": h.chunk.text[:200],
        }
        for i, h in enumerate(grounded, 1)
    ]
    return {
        "answer": text,
        "citations": citations,
        "abstained": False,
        "invalid_citations": invalid_citations(text, len(grounded)),
        "blocked_sources": blocked_sources,
    }, result


def evaluate(index: HybridIndex, k: int = 3) -> dict[str, Any]:
    """Document-level recall@k and MRR on the golden set, for each retrieval mode (admin view)."""
    out: dict[str, Any] = {"k": k, "n_questions": len(GOLDEN)}
    titles = sorted({c.title for c in index.chunks})
    for mode in ("bm25", "dense", "hybrid"):
        ranked: list[list[int]] = []
        relevant: list[set[int]] = []
        for g in GOLDEN:
            seen: list[int] = []
            for h in index.search(g.question, Role.ADMIN, k=20, mode=mode):
                t = titles.index(h.chunk.title)
                if t not in seen:
                    seen.append(t)
            ranked.append(seen)
            relevant.append(
                {titles.index(g.expected_title)} if g.expected_title in titles else set()
            )
        out[mode] = {
            "recall_at_k": round(recall_at_k(ranked, relevant, k), 3),
            "recall_at_1": round(recall_at_k(ranked, relevant, 1), 3),
            "mrr": round(mrr(ranked, relevant), 3),
        }
    return out
