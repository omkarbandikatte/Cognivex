from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field

from cognivex_api.core.db import Seed, SessionDep
from cognivex_api.core.model_store import ModelNotFoundError, ModelStore
from cognivex_api.core.security import Principal, Role, require_role
from cognivex_api.modules.audit.service import record
from cognivex_api.modules.llm import service

router = APIRouter(prefix="/v1/llm", tags=["llm"])
BASE = "tiny_gpt"


def _store(request: Request) -> ModelStore:
    store: ModelStore = request.app.state.model_store
    return store


class PretrainIn(BaseModel):
    steps: int = Field(default=400, ge=10, le=5000)


class GenerateIn(BaseModel):
    prompt: str = Field(min_length=1, max_length=500)
    max_new_tokens: int = Field(default=40, ge=1, le=200)
    # below ~0.05, logits / T overflows to inf and sampling probabilities become NaN (fuzzing)
    temperature: float = Field(default=0.8, ge=0.05, le=2.0)
    top_k: int = Field(default=20, ge=1, le=500)
    seed: Seed = 0


@router.post("/pretrain", status_code=status.HTTP_201_CREATED)
def pretrain(
    body: PretrainIn,
    session: SessionDep,
    store: Annotated[ModelStore, Depends(_store)],
    principal: Annotated[Principal, Depends(require_role(Role.ADMIN))],
) -> dict[str, Any]:
    try:
        artefact, meta = service.pretrain(session, principal.tenant_id, steps=body.steps)
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    version = store.save(principal.tenant_id, BASE, artefact, meta)
    record(session, principal, "llm.pretrain", f"model:{BASE}:{version}")
    return {"model": BASE, "version": version, "meta": meta}


@router.post("/generate")
def generate(
    body: GenerateIn,
    store: Annotated[ModelStore, Depends(_store)],
    principal: Annotated[Principal, Depends(require_role(Role.ANALYST))],
) -> dict[str, Any]:
    try:
        stored = store.load(principal.tenant_id, BASE)
    except ModelNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    out = service.generate(
        stored.model, body.prompt, body.max_new_tokens, body.temperature, body.top_k, body.seed
    )
    return {
        **out,
        "model_version": stored.meta.get("version"),
        "warning": "educational ~100k-param model",
    }
