from datetime import date
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from pydantic import BaseModel

from cognivex_api.core.db import SessionDep
from cognivex_api.core.model_store import ModelNotFoundError, ModelStore
from cognivex_api.core.observability import Metrics
from cognivex_api.core.security import Principal, Role, require_role
from cognivex_api.modules.audit.service import record
from cognivex_api.modules.insights import churn
from cognivex_api.modules.mlops import churn_ops, onnx_export, registry
from cognivex_api.modules.mlops.models import ModelVersion

router = APIRouter(tags=["mlops"])
ONNX_MODEL = "visual_inspection_onnx"


def _store(request: Request) -> ModelStore:
    store: ModelStore = request.app.state.model_store
    return store


class PromoteIn(BaseModel):
    stage: str = "production"


def _out(mv: ModelVersion) -> dict[str, Any]:
    return {
        "name": mv.name,
        "version": mv.version,
        "stage": mv.stage,
        "metrics": mv.metrics,
        "lineage": mv.lineage,
        "evidence": mv.evidence,
        "registered_by": mv.registered_by,
        "promoted_by": mv.promoted_by,
    }


@router.get("/metrics", response_class=Response)
def metrics(
    request: Request, principal: Annotated[Principal, Depends(require_role(Role.ADMIN))]
) -> Response:
    """Prometheus scrape endpoint. Admin-only: route names and volumes are operational data."""
    m: Metrics = request.app.state.metrics
    return Response(m.render(), media_type="text/plain; version=0.0.4")


@router.get("/v1/mlops/registry")
def list_registry(
    session: SessionDep,
    principal: Annotated[Principal, Depends(require_role(Role.ANALYST))],
    name: Annotated[str | None, Query(max_length=64)] = None,
) -> list[dict[str, Any]]:
    return [_out(mv) for mv in registry.list_versions(session, principal.tenant_id, name)]


# Declared BEFORE /{name}/{version}: Starlette matches routes in order, and "rollback" would
# otherwise be captured as a version string.
@router.post("/v1/mlops/registry/{name}/rollback")
def rollback(
    name: str,
    session: SessionDep,
    principal: Annotated[Principal, Depends(require_role(Role.ADMIN))],
) -> dict[str, Any]:
    try:
        mv = registry.rollback(session, principal.tenant_id, name, principal.key_id)
    except registry.RegistryError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    record(session, principal, "mlops.rollback", f"model:{name}:{mv.version}")
    session.commit()
    return _out(mv)


@router.post("/v1/mlops/registry/{name}/{version}", status_code=status.HTTP_201_CREATED)
def register(
    name: str,
    version: str,
    session: SessionDep,
    store: Annotated[ModelStore, Depends(_store)],
    principal: Annotated[Principal, Depends(require_role(Role.ADMIN))],
) -> dict[str, Any]:
    try:
        mv = registry.register(session, store, principal.tenant_id, name, version, principal.key_id)
    except (ModelNotFoundError, ValueError) as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    except registry.RegistryError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    record(session, principal, "mlops.register", f"model:{name}:{version}")
    session.commit()
    return _out(mv)


@router.post("/v1/mlops/registry/{name}/{version}/promote")
def promote(
    name: str,
    version: str,
    body: PromoteIn,
    session: SessionDep,
    store: Annotated[ModelStore, Depends(_store)],
    principal: Annotated[Principal, Depends(require_role(Role.ADMIN))],
) -> dict[str, Any]:
    try:
        mv = registry.get(session, principal.tenant_id, name, version)
    except LookupError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    evidence = None
    if body.stage == "production" and name == churn.MODEL_NAME:  # automated statistical gate
        champion = registry.serving_version(session, principal.tenant_id, name)
        evidence = churn_ops.compare(store, session, principal.tenant_id, champion, version)
        if not evidence["passed"]:
            record(session, principal, "mlops.promote.blocked", f"model:{name}:{version}")
            session.commit()
            raise HTTPException(
                status.HTTP_409_CONFLICT, {"message": "promotion gate failed", "evidence": evidence}
            )
    try:
        registry.transition(session, mv, body.stage, principal.key_id, evidence)
    except registry.RegistryError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    record(session, principal, f"mlops.stage.{body.stage}", f"model:{name}:{version}")
    session.commit()
    return _out(mv)


@router.get("/v1/mlops/churn/drift")
def churn_drift(
    session: SessionDep,
    store: Annotated[ModelStore, Depends(_store)],
    principal: Annotated[Principal, Depends(require_role(Role.ANALYST))],
    as_of: Annotated[date | None, Query()] = None,
) -> dict[str, Any]:
    version = registry.serving_version(session, principal.tenant_id, churn.MODEL_NAME)
    try:
        return churn_ops.drift_report(
            store, session, principal.tenant_id, version, as_of or date.today()
        )
    except ModelNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    except churn_ops.MissingTrainingWindowError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc


@router.post("/v1/mlops/vision/export", status_code=status.HTTP_201_CREATED)
def export_vision(
    session: SessionDep,
    store: Annotated[ModelStore, Depends(_store)],
    principal: Annotated[Principal, Depends(require_role(Role.ADMIN))],
) -> dict[str, Any]:
    try:
        stored = store.load(principal.tenant_id, "visual_inspection")
    except ModelNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    onnx_bytes = onnx_export.export(stored.model)
    report = onnx_export.benchmark(stored.model, onnx_bytes)
    version = store.save(
        principal.tenant_id,
        ONNX_MODEL,
        onnx_bytes,
        {"source_version": stored.meta["version"], "benchmark": report},
    )
    record(session, principal, "mlops.onnx.export", f"model:{ONNX_MODEL}:{version}")
    session.commit()
    return {
        "model": ONNX_MODEL,
        "version": version,
        "source_version": stored.meta["version"],
        "benchmark": report,
    }
