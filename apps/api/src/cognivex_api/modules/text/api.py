import contextlib
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, Field

from cognivex_api.core.db import SessionDep
from cognivex_api.core.model_store import ModelNotFoundError, ModelStore
from cognivex_api.core.security import Principal, Role, require_role
from cognivex_api.modules.audit.service import record
from cognivex_api.modules.ingestion.pii import mask_pii
from cognivex_api.modules.text import service
from cognivex_api.modules.text.models import SupportTicket

router = APIRouter(prefix="/v1/text", tags=["text"])


def _store(request: Request) -> ModelStore:
    store: ModelStore = request.app.state.model_store
    return store


class TicketIn(BaseModel):
    subject: str = Field(min_length=1, max_length=300)
    body: str = Field(min_length=1, max_length=10_000)


@router.post("/tickets/train", status_code=status.HTTP_201_CREATED)
def train(
    session: SessionDep,
    store: Annotated[ModelStore, Depends(_store)],
    principal: Annotated[Principal, Depends(require_role(Role.ADMIN))],
) -> dict[str, Any]:
    try:
        models, meta = service.train_router(session, principal.tenant_id)
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    version = store.save(principal.tenant_id, service.MODEL_NAME, models, meta)
    record(session, principal, "text.router.train", f"model:{service.MODEL_NAME}:{version}")
    return {"model": service.MODEL_NAME, "version": version, "meta": meta}


@router.post("/tickets/analyse")
def analyse(
    ticket: TicketIn,
    store: Annotated[ModelStore, Depends(_store)],
    principal: Annotated[Principal, Depends(require_role(Role.VIEWER))],
) -> dict[str, Any]:
    try:
        stored = store.load(principal.tenant_id, service.MODEL_NAME)
    except ModelNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    return service.analyse(stored.model, ticket.subject, ticket.body)


@router.post("/tickets", status_code=status.HTTP_201_CREATED)
def create_ticket(
    ticket: TicketIn,
    session: SessionDep,
    store: Annotated[ModelStore, Depends(_store)],
    principal: Annotated[Principal, Depends(require_role(Role.VIEWER))],
) -> dict[str, Any]:
    """Store a new ticket (PII masked) and auto-route it if a router is trained."""
    analysis: dict[str, Any] | None = None
    with contextlib.suppress(ModelNotFoundError):  # no router yet: store unrouted
        analysis = service.analyse(
            store.load(principal.tenant_id, service.MODEL_NAME).model, ticket.subject, ticket.body
        )
    row = SupportTicket(
        tenant_id=principal.tenant_id,
        subject=mask_pii(ticket.subject),
        body=mask_pii(ticket.body),
        predicted_category=analysis["category"] if analysis else None,
    )
    session.add(row)
    session.commit()
    return {"id": row.id, "routed_to": row.predicted_category, "analysis": analysis}


@router.get("/topics")
def get_topics(
    session: SessionDep,
    principal: Annotated[Principal, Depends(require_role(Role.ANALYST))],
    k: Annotated[int, Query(ge=2, le=10)] = 4,
) -> dict[str, Any]:
    return {"method": "NMF on TF-IDF", "topics": service.topics(session, principal.tenant_id, k)}
