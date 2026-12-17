from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request, status

from cognivex_api.core.db import SessionDep
from cognivex_api.core.model_store import ModelNotFoundError, ModelStore
from cognivex_api.core.security import Principal, Role, require_role
from cognivex_api.modules.audit.service import record
from cognivex_api.modules.neural import service

router = APIRouter(prefix="/v1/neural", tags=["neural"])
MODEL = "demand_lstm"


def _store(request: Request) -> ModelStore:
    store: ModelStore = request.app.state.model_store
    return store


@router.post("/demand/train", status_code=status.HTTP_201_CREATED)
def train_demand(
    session: SessionDep,
    store: Annotated[ModelStore, Depends(_store)],
    principal: Annotated[Principal, Depends(require_role(Role.ADMIN))],
) -> dict[str, Any]:
    try:
        artefact, meta = service.train_demand_lstm(session, principal.tenant_id)
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    version = store.save(principal.tenant_id, MODEL, artefact, meta)
    record(session, principal, "neural.demand.train", f"model:{MODEL}:{version}")
    return {"model": MODEL, "version": version, "meta": meta}


@router.get("/demand/forecast")
def demand_forecast(
    session: SessionDep,
    store: Annotated[ModelStore, Depends(_store)],
    principal: Annotated[Principal, Depends(require_role(Role.ANALYST))],
) -> dict[str, Any]:
    try:
        stored = store.load(principal.tenant_id, MODEL)
    except ModelNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    return {
        "model_version": stored.meta["version"],
        "beats_baseline": stored.meta["beats_baseline"],
        "forecast": service.forecast_demand(
            stored.model, stored.meta, session, principal.tenant_id
        ),
    }


@router.get("/anomalous-orders")
def anomalous_orders(
    session: SessionDep,
    principal: Annotated[Principal, Depends(require_role(Role.ANALYST))],
) -> dict[str, Any]:
    return service.anomalous_orders(session, principal.tenant_id)
