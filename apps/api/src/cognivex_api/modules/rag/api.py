from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select

from cognivex_api.core.db import SessionDep
from cognivex_api.core.security import Principal, Role, require_role
from cognivex_api.modules.audit.service import record
from cognivex_api.modules.genai import service as genai
from cognivex_api.modules.genai.gateway import AllProvidersFailedError, Gateway
from cognivex_api.modules.rag import service
from cognivex_api.modules.rag.index import HybridIndex
from cognivex_api.modules.rag.models import KBDocument

router = APIRouter(prefix="/v1/rag", tags=["rag"])


def _cache(request: Request) -> service.IndexCache:
    cache: service.IndexCache = request.app.state.rag_indexes
    return cache


def _index(session: Any, cache: service.IndexCache, tenant_id: int) -> HybridIndex:
    try:
        return cache.get(session, tenant_id)
    except ValueError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "knowledge base is empty") from exc


class DocumentIn(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    markdown: str = Field(min_length=1, max_length=200_000)
    min_role: Role = Role.VIEWER

    @field_validator("title", "markdown")
    @classmethod
    def require_text(cls, value: str) -> str:
        if not value.strip() or "\x00" in value:
            raise ValueError("Provide non-empty text")
        return value


@router.get("/library")
def library(
    session: SessionDep,
    principal: Annotated[Principal, Depends(require_role(Role.VIEWER))],
    document_id: Annotated[int | None, Query(ge=1, le=2147483647)] = None,
    offset: Annotated[int, Query(ge=0, le=2147483647)] = 0,
    title: Annotated[str, Query(max_length=200)] = "",
) -> dict[str, Any]:
    scope = (
        KBDocument.tenant_id == principal.tenant_id,
        KBDocument.min_role.in_([r.value for r in Role if r.rank <= principal.role.rank]),
    )
    if document_id is not None:
        doc = session.scalar(select(KBDocument).where(*scope, KBDocument.id == document_id))
        if doc is None:
            raise HTTPException(404, "Document not found")
        return {"title": doc.title, "content": doc.content, "min_role": doc.min_role}

    query = select(
        KBDocument.id, KBDocument.title, KBDocument.min_role, KBDocument.created_at
    ).where(*scope)
    if title.strip():
        query = query.where(KBDocument.title.icontains(title.strip(), autoescape=True))
    rows = (
        session.execute(query.order_by(KBDocument.id.desc()).offset(offset).limit(11))
        .mappings()
        .all()
    )
    return {"documents": [dict(row) for row in rows[:10]], "has_more": len(rows) > 10}


class QueryIn(BaseModel):
    question: str = Field(min_length=1, max_length=1_000)
    k: int = Field(default=4, ge=1, le=10)
    mode: Literal["bm25", "dense", "hybrid"] = "hybrid"


@router.post("/documents", status_code=status.HTTP_201_CREATED)
def add_document(
    body: DocumentIn,
    session: SessionDep,
    principal: Annotated[Principal, Depends(require_role(Role.ADMIN))],
) -> dict[str, Any]:
    doc = service.ingest(session, principal.tenant_id, body.title, body.markdown, body.min_role)
    record(session, principal, "rag.document.create", f"kb_document:{doc.id}")
    session.commit()
    n = service.index_version(session, principal.tenant_id)[0]
    return {"id": doc.id, "title": doc.title, "min_role": doc.min_role, "tenant_chunks": n}


@router.post("/search")
def search(
    body: QueryIn,
    session: SessionDep,
    cache: Annotated[service.IndexCache, Depends(_cache)],
    principal: Annotated[Principal, Depends(require_role(Role.VIEWER))],
) -> dict[str, Any]:
    hits = _index(session, cache, principal.tenant_id).search(
        body.question, principal.role, body.k, body.mode
    )
    return {
        "mode": body.mode,
        "hits": [
            {
                "chunk_id": h.chunk.id,
                "title": h.chunk.title,
                "heading": h.chunk.heading,
                "score": h.score,
                "lexical": h.lexical,
                "dense": h.dense,
                "text": h.chunk.text,
            }
            for h in hits
        ],
    }


@router.post("/answer")
def answer(
    body: QueryIn,
    request: Request,
    session: SessionDep,
    cache: Annotated[service.IndexCache, Depends(_cache)],
    principal: Annotated[Principal, Depends(require_role(Role.VIEWER))],
) -> dict[str, Any]:
    gateway: Gateway = request.app.state.gateway
    try:
        genai.check_quota(
            session, principal.tenant_id, request.app.state.settings.llm_daily_token_budget
        )
    except genai.QuotaExceededError as exc:
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, str(exc)) from exc
    index = _index(session, cache, principal.tenant_id)
    try:
        out, result = service.answer(gateway, index, principal, body.question, body.k, body.mode)
    except AllProvidersFailedError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc
    if result is not None:
        genai.record_usage(session, principal.tenant_id, "rag", [result])
    return out


@router.get("/eval")
def evaluate(
    session: SessionDep,
    cache: Annotated[service.IndexCache, Depends(_cache)],
    principal: Annotated[Principal, Depends(require_role(Role.ADMIN))],
) -> dict[str, Any]:
    return service.evaluate(_index(session, cache, principal.tenant_id))
