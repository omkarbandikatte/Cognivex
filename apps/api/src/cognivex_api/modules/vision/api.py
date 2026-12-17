from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status
from pydantic import BaseModel, Field

from cognivex_api.core.db import SessionDep
from cognivex_api.core.model_store import ModelNotFoundError, ModelStore
from cognivex_api.core.security import Principal, Role, require_role
from cognivex_api.modules.audit.service import record
from cognivex_api.modules.vision import service
from cognivex_api.modules.vision.synth import SIZE

router = APIRouter(prefix="/v1/vision", tags=["vision"])
MODEL = "visual_inspection"


def _store(request: Request) -> ModelStore:
    store: ModelStore = request.app.state.model_store
    return store


class TrainIn(BaseModel):
    n_train: int = Field(default=1200, ge=200, le=5000)
    epochs: int = Field(default=30, ge=1, le=100)
    source_epochs: int = Field(default=25, ge=1, le=100)


async def _read(file: UploadFile, size: tuple[int, int] | None) -> Any:
    data = await file.read(service.MAX_UPLOAD_BYTES + 1)  # never read unbounded input
    try:
        return service.decode_image(data, size)
    except service.ImageError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc


@router.post("/train", status_code=status.HTTP_201_CREATED)
def train(
    body: TrainIn,
    session: SessionDep,
    store: Annotated[ModelStore, Depends(_store)],
    principal: Annotated[Principal, Depends(require_role(Role.ADMIN))],
) -> dict[str, Any]:
    artefact, meta = service.train(
        n_train=body.n_train, epochs=body.epochs, source_epochs=body.source_epochs
    )
    version = store.save(principal.tenant_id, MODEL, artefact, meta)
    record(session, principal, "vision.train", f"model:{MODEL}:{version}")
    session.commit()
    return {"model": MODEL, "version": version, "meta": meta}


@router.post("/inspect")
async def inspect(
    store: Annotated[ModelStore, Depends(_store)],
    principal: Annotated[Principal, Depends(require_role(Role.VIEWER))],
    file: Annotated[UploadFile, File(description="PNG/JPEG/BMP of a bearing face")],
) -> dict[str, Any]:
    img = await _read(file, (SIZE, SIZE))
    try:
        stored = store.load(principal.tenant_id, MODEL)
    except ModelNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    return service.inspect(stored.model, img)


@router.post("/ocr")
async def ocr(
    principal: Annotated[Principal, Depends(require_role(Role.VIEWER))],
    file: Annotated[UploadFile, File(description="image of a printed serial label")],
) -> dict[str, Any]:
    return service.ocr(await _read(file, None))
