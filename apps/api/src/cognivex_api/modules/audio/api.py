from typing import Annotated, Any, Literal

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from pydantic import BaseModel, Field

from cognivex_api.core.db import SessionDep
from cognivex_api.core.model_store import ModelNotFoundError, ModelStore
from cognivex_api.core.security import Principal, Role, require_role
from cognivex_api.modules.audio import service
from cognivex_api.modules.audit.service import record

router = APIRouter(prefix="/v1/audio", tags=["audio"])
MODEL = "voice_commands"


def _store(request: Request) -> ModelStore:
    store: ModelStore = request.app.state.model_store
    return store


class TrainIn(BaseModel):
    n_speakers: int = Field(default=40, ge=4, le=200)
    epochs: int = Field(default=15, ge=1, le=100)
    eval_reps: int = Field(default=3, ge=1, le=10)


class SpeakIn(BaseModel):
    text: str = Field(min_length=1, max_length=200)


@router.post("/train", status_code=status.HTTP_201_CREATED)
def train(
    body: TrainIn,
    session: SessionDep,
    store: Annotated[ModelStore, Depends(_store)],
    principal: Annotated[Principal, Depends(require_role(Role.ADMIN))],
) -> dict[str, Any]:
    artefact, meta = service.train(
        n_speakers=body.n_speakers, epochs=body.epochs, eval_reps=body.eval_reps
    )
    version = store.save(principal.tenant_id, MODEL, artefact, meta)
    record(session, principal, "audio.train", f"model:{MODEL}:{version}")
    session.commit()
    return {"model": MODEL, "version": version, "meta": meta}


@router.post("/transcribe")
async def transcribe(
    store: Annotated[ModelStore, Depends(_store)],
    principal: Annotated[Principal, Depends(require_role(Role.VIEWER))],
    file: Annotated[UploadFile, File(description="16-bit PCM WAV, <= 60 s")],
    recogniser: Annotated[Literal["dtw", "cnn"], Query()] = "dtw",
) -> dict[str, Any]:
    data = await file.read(service.MAX_WAV_BYTES + 1)
    try:
        audio = service.decode_wav(data)
    except service.AudioError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    try:
        stored = store.load(principal.tenant_id, MODEL)
    except ModelNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    return service.transcribe(stored.model, audio, recogniser)


@router.post(
    "/synthesize", response_class=Response, responses={200: {"content": {"audio/wav": {}}}}
)
def synthesize(
    body: SpeakIn, principal: Annotated[Principal, Depends(require_role(Role.VIEWER))]
) -> Response:
    try:
        audio = service.synthesize(body.text)
    except service.AudioError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    return Response(service.encode_wav(audio), media_type="audio/wav")
