from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, UploadFile, status
from pydantic import BaseModel
from sqlalchemy import select

from cognivex_api.core.db import DbId, SessionDep
from cognivex_api.core.security import Principal, Role, require_role
from cognivex_api.modules.audit.service import record
from cognivex_api.modules.ingestion.models import IngestionRun
from cognivex_api.modules.ingestion.pipeline import IngestionError, run_ingestion

router = APIRouter(prefix="/v1/ingestion", tags=["ingestion"])
MAX_UPLOAD_BYTES = 5 * 1024 * 1024


class RunOut(BaseModel):
    id: int
    source: str
    status: str
    report: dict[str, Any]


@router.post("/orders", response_model=RunOut, status_code=status.HTTP_201_CREATED)
async def upload_orders(
    file: UploadFile,
    session: SessionDep,
    principal: Annotated[Principal, Depends(require_role(Role.ANALYST))],
) -> RunOut:
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, "file larger than 5 MB")
    try:
        run = run_ingestion(session, principal.tenant_id, raw, file.filename or "upload.csv")
    except IngestionError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    record(session, principal, "ingestion.orders.upload", f"ingestion_run:{run.id}")
    return RunOut(id=run.id, source=run.source, status=run.status, report=run.report)


@router.get("/runs/{run_id}", response_model=RunOut)
def get_run(
    run_id: DbId,
    session: SessionDep,
    principal: Annotated[Principal, Depends(require_role(Role.VIEWER))],
) -> RunOut:
    run = session.scalar(
        select(IngestionRun).where(
            IngestionRun.id == run_id, IngestionRun.tenant_id == principal.tenant_id
        )
    )
    if run is None:  # 404 (not 403) for other tenants' runs: don't reveal they exist
        raise HTTPException(status.HTTP_404_NOT_FOUND, "run not found")
    return RunOut(id=run.id, source=run.source, status=run.status, report=run.report)
