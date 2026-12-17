from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, Field
from sqlalchemy import select

from cognivex_api.core.db import SessionDep
from cognivex_api.core.model_store import ModelNotFoundError, ModelStore
from cognivex_api.core.security import Principal, Role, require_role
from cognivex_api.modules.audit.models import AuditEvent
from cognivex_api.modules.audit.service import record, verify_chain
from cognivex_api.modules.insights import churn
from cognivex_api.modules.mlops import churn_ops, registry
from cognivex_api.modules.security import assessments, injection, output_guard

router = APIRouter(prefix="/v1/security", tags=["security"])


def _store(request: Request) -> ModelStore:
    store: ModelStore = request.app.state.model_store
    return store


class ScanIn(BaseModel):
    text: str = Field(min_length=1, max_length=20_000)


@router.post("/scan")
def scan(
    body: ScanIn, principal: Annotated[Principal, Depends(require_role(Role.VIEWER))]
) -> dict[str, Any]:
    """Prompt-injection score plus output-guard findings for a piece of text."""
    guarded = output_guard.guard(body.text)
    return {**injection.scan(body.text), "output_findings": guarded["findings"]}


@router.get("/injection/eval")
def injection_eval(
    principal: Annotated[Principal, Depends(require_role(Role.ADMIN))],
) -> dict[str, Any]:
    return injection.evaluate()


@router.get("/audit")
def audit_log(
    session: SessionDep,
    principal: Annotated[Principal, Depends(require_role(Role.ADMIN))],
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
) -> list[dict[str, Any]]:
    rows = session.scalars(
        select(AuditEvent)
        .where(AuditEvent.tenant_id == principal.tenant_id)
        .order_by(AuditEvent.id.desc())
        .limit(limit)
    ).all()
    return [
        {
            "id": e.id,
            "actor_key_id": e.actor_key_id,
            "action": e.action,
            "resource": e.resource,
            "request_id": e.request_id,
            "at": e.at.isoformat(),
            "hash": e.hash,
        }
        for e in rows
    ]


@router.get("/audit/verify")
def audit_verify(
    session: SessionDep, principal: Annotated[Principal, Depends(require_role(Role.ADMIN))]
) -> dict[str, Any]:
    return verify_chain(session, principal.tenant_id)


@router.get("/fairness/churn")
def churn_fairness(
    session: SessionDep,
    store: Annotated[ModelStore, Depends(_store)],
    principal: Annotated[Principal, Depends(require_role(Role.ANALYST))],
    threshold: Annotated[float, Query(gt=0, lt=1)] = 0.5,
) -> dict[str, Any]:
    version = registry.serving_version(session, principal.tenant_id, churn.MODEL_NAME)
    try:
        stored = store.load(principal.tenant_id, churn.MODEL_NAME, version)
    except ModelNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    report = assessments.churn_fairness(
        stored.model, churn_ops.evaluation_set(session, principal.tenant_id), threshold
    )
    return {"model_version": stored.meta["version"], **report}


@router.post("/robustness/vision")
def vision_robustness(
    session: SessionDep,
    store: Annotated[ModelStore, Depends(_store)],
    principal: Annotated[Principal, Depends(require_role(Role.ADMIN))],
) -> dict[str, Any]:
    try:
        stored = store.load(principal.tenant_id, "visual_inspection")
    except ModelNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    record(
        session,
        principal,
        "security.robustness.vision",
        f"model:visual_inspection:{stored.meta['version']}",
    )
    return {"model_version": stored.meta["version"], **assessments.vision_robustness(stored.model)}
