from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field

from cognivex_api.core.db import SessionDep
from cognivex_api.core.security import Principal, Role, require_role
from cognivex_api.modules.audit.service import record
from cognivex_api.modules.genai import service as genai
from cognivex_api.modules.genai.gateway import AllProvidersFailedError, Gateway
from cognivex_api.modules.rag import service
from cognivex_api.modules.rag.index import HybridIndex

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
