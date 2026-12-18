from typing import Annotated, Any, Literal

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, Field, field_validator

from cognivex_api.core.db import Seed, SessionDep
from cognivex_api.core.model_store import ModelNotFoundError, ModelStore
from cognivex_api.core.security import Principal, Role, require_role
from cognivex_api.modules.audit.service import record
from cognivex_api.modules.rl import service

router = APIRouter(prefix="/v1/rl", tags=["reinforcement-learning"])
MODEL = "inventory_policy"
NAME = r"^[a-z0-9][a-z0-9_-]{0,79}$"
_rng = np.random.default_rng()


def _store(request: Request) -> ModelStore:
    store: ModelStore = request.app.state.model_store
    return store


class ExperimentIn(BaseModel):
    name: str = Field(pattern=NAME)
    arms: list[str] = Field(min_length=2, max_length=10)

    @field_validator("arms")
    @classmethod
    def _arm_names(cls, v: list[str]) -> list[str]:
        import re

        if not all(re.fullmatch(NAME, a) for a in v):
            raise ValueError("arm names: lowercase letters, digits, '-' and '_'")
        return v


class RewardIn(BaseModel):
    arm: str
    reward: Literal[0, 1]


class SimulateIn(BaseModel):
    probs: list[float] = Field(min_length=2, max_length=10)
    horizon: int = Field(default=2000, ge=10, le=20_000)
    runs: int = Field(default=5, ge=1, le=20)

    @field_validator("probs")
    @classmethod
    def _probs(cls, v: list[float]) -> list[float]:
        if not all(0 <= p <= 1 for p in v):
            raise ValueError("probabilities must be in [0, 1]")
        return v


class InventoryTrainIn(BaseModel):
    seed: Seed = 0
    q_episodes: int = Field(default=3000, ge=100, le=20_000)
    dqn_steps: int = Field(default=30_000, ge=1000, le=200_000)
    ppo_iterations: int = Field(default=150, ge=5, le=1000)


@router.post("/experiments", status_code=status.HTTP_201_CREATED)
def create_experiment(
    body: ExperimentIn,
    session: SessionDep,
    principal: Annotated[Principal, Depends(require_role(Role.ANALYST))],
) -> dict[str, Any]:
    try:
        exp = service.create_experiment(session, principal.tenant_id, body.name, body.arms)
    except service.RLError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    record(session, principal, "rl.experiment.create", f"bandit:{exp.name}")
    session.commit()
    return {"name": exp.name, "arms": body.arms}


def _load(session: Any, principal: Principal, name: str) -> tuple[Any, list[Any]]:
    try:
        return service.get_experiment(session, principal.tenant_id, name)
    except LookupError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "experiment not found") from exc


@router.post("/experiments/{name}/assign")
def assign(
    name: str,
    session: SessionDep,
    principal: Annotated[Principal, Depends(require_role(Role.VIEWER))],
) -> dict[str, str]:
    _, arms = _load(session, principal, name)
    return {"arm": service.assign(arms, _rng)}


@router.post("/experiments/{name}/reward", status_code=status.HTTP_204_NO_CONTENT)
def reward(
    name: str,
    body: RewardIn,
    session: SessionDep,
    principal: Annotated[Principal, Depends(require_role(Role.VIEWER))],
) -> None:
    _, arms = _load(session, principal, name)
    arm = next((a for a in arms if a.name == body.arm), None)
    if arm is None:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"unknown arm {body.arm!r}")
    service.record_reward(session, arm, body.reward)
    session.commit()


@router.get("/experiments/{name}")
def summary(
    name: str,
    session: SessionDep,
    principal: Annotated[Principal, Depends(require_role(Role.VIEWER))],
) -> dict[str, Any]:
    exp, arms = _load(session, principal, name)
    return {"name": exp.name, "arms": service.summarise(arms, _rng)}


@router.post("/bandits/simulate")
def simulate(
    body: SimulateIn, principal: Annotated[Principal, Depends(require_role(Role.ANALYST))]
) -> dict[str, Any]:
    return service.simulate(body.probs, body.horizon, body.runs)


@router.post("/inventory/train", status_code=status.HTTP_201_CREATED)
def train_inventory(
    body: InventoryTrainIn,
    session: SessionDep,
    store: Annotated[ModelStore, Depends(_store)],
    principal: Annotated[Principal, Depends(require_role(Role.ADMIN))],
) -> dict[str, Any]:
    policies, meta = service.train_inventory(
        body.seed, body.q_episodes, body.dqn_steps, body.ppo_iterations
    )
    version = store.save(principal.tenant_id, MODEL, policies, meta)
    record(session, principal, "rl.inventory.train", f"model:{MODEL}:{version}")
    session.commit()
    return {"model": MODEL, "version": version, "meta": meta}


@router.get("/inventory/recommend")
def recommend(
    store: Annotated[ModelStore, Depends(_store)],
    principal: Annotated[Principal, Depends(require_role(Role.VIEWER))],
    stock: Annotated[int, Query(ge=0, le=20)],
    method: Annotated[Literal["optimal", "s_S", "q_learning", "dqn", "ppo"], Query()] = "ppo",
) -> dict[str, Any]:
    try:
        stored = store.load(principal.tenant_id, MODEL)
    except ModelNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    policies: dict[str, list[int]] = stored.model
    return {
        "stock": stock,
        "method": method,
        "order": policies[method][stock],
        "optimal_order": policies["optimal"][stock],
        "version": stored.meta.get("version"),
    }
