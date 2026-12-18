import json
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel, Field
from sqlalchemy import select

from cognivex_api.core.db import DbId, SessionDep
from cognivex_api.core.security import Principal, Role, require_role
from cognivex_api.modules.agents import agent, evaluation, mcp
from cognivex_api.modules.agents.models import AgentRun, AgentStep
from cognivex_api.modules.audit.service import record

router = APIRouter(tags=["agents"])


class RunIn(BaseModel):
    goal: str = Field(min_length=3, max_length=1000)


class ApprovalIn(BaseModel):
    approved: bool


def _ctx(request: Request, session: Any, principal: Principal) -> dict[str, Any]:
    return {
        "session": session,
        "principal": principal,
        "gateway": request.app.state.gateway,
        "rag": request.app.state.rag_indexes,
    }


def _out(run: AgentRun) -> dict[str, Any]:
    return {
        "id": run.id,
        "status": run.status,
        "goal": run.goal,
        "steps": run.steps,
        "plan": run.state.get("plan"),
        "answer": run.state.get("answer"),
        "pending_approval": run.state.get("pending_approval"),
        "memories": run.state.get("memories"),
        "error": run.state.get("error"),
    }


def _get(session: Any, principal: Principal, run_id: int) -> AgentRun:
    run: AgentRun | None = session.get(AgentRun, run_id)
    if run is None or run.tenant_id != principal.tenant_id:  # same 404 for "not yours": no probing
        raise HTTPException(status.HTTP_404_NOT_FOUND, "run not found")
    return run


@router.post("/v1/agents/runs", status_code=status.HTTP_201_CREATED)
def create_run(
    body: RunIn,
    request: Request,
    session: SessionDep,
    principal: Annotated[Principal, Depends(require_role(Role.ANALYST))],
) -> dict[str, Any]:
    run = agent.start_run(_ctx(request, session, principal), body.goal)
    record(session, principal, "agent.run.start", f"agent_run:{run.id}")
    session.commit()
    return _out(run)


@router.get("/v1/agents/runs/{run_id}")
def get_run(
    run_id: DbId,
    session: SessionDep,
    principal: Annotated[Principal, Depends(require_role(Role.ANALYST))],
) -> dict[str, Any]:
    run = _get(session, principal, run_id)
    steps = session.scalars(
        select(AgentStep).where(AgentStep.run_id == run.id).order_by(AgentStep.idx)
    ).all()
    return {
        **_out(run),
        "trace": [{"idx": s.idx, "node": s.node, "detail": s.detail} for s in steps],
    }


@router.post("/v1/agents/runs/{run_id}/approval")
def approve(
    run_id: DbId,
    body: ApprovalIn,
    request: Request,
    session: SessionDep,
    principal: Annotated[Principal, Depends(require_role(Role.ADMIN))],
) -> dict[str, Any]:
    run = _get(session, principal, run_id)
    if run.status != "awaiting_approval":
        raise HTTPException(status.HTTP_409_CONFLICT, f"run is {run.status}, not awaiting approval")
    if principal.key_id == run.actor_key_id:  # separation of duties
        raise HTTPException(
            status.HTTP_403_FORBIDDEN, "the requester cannot approve their own action"
        )
    record(
        session,
        principal,
        f"agent.approval.{'granted' if body.approved else 'rejected'}",
        f"agent_run:{run.id}:{run.state.get('approval_key')}",
    )
    session.commit()
    run = agent.resume_run(_ctx(request, session, principal), run, body.approved)
    return _out(run)


@router.get("/v1/agents/eval")
def run_eval(
    request: Request,
    session: SessionDep,
    principal: Annotated[Principal, Depends(require_role(Role.ADMIN))],
) -> dict[str, Any]:
    return evaluation.evaluate(_ctx(request, session, principal))


@router.post("/mcp", response_model=None)
async def mcp_endpoint(
    request: Request,
    session: SessionDep,
    principal: Annotated[Principal, Depends(require_role(Role.VIEWER))],
) -> Any:
    try:
        payload = json.loads(await request.body())
    except (json.JSONDecodeError, UnicodeDecodeError):
        return mcp._error(None, -32700, "parse error")
    result = mcp.handle(payload, session, principal, request.app.state.rag_indexes)
    if result is None:
        return Response(status_code=status.HTTP_202_ACCEPTED)
    return result
