"""The Cognivex operations agent: recall -> plan -> (route -> act)* -> summarise.

* plan: split the goal into sub-tasks (plan-and-execute). Deterministic here ("... and ...",
  "then", ";"). With a real model this node asks the LLM for a JSON plan validated by schema.
* route (supervisor): the gateway's tool-calling picks a specialist for the sub-task.
* act: the specialist picks a tool (gateway tool-calling) and runs it. A tool that
  `requires_approval` interrupts the graph until an admin approves or rejects it.
* summarise: compose the answer from the step results and save a long-term memory.
"""

import json
import re
from dataclasses import dataclass
from typing import Any

from sqlalchemy.orm import Session

from cognivex_api.core.security import Principal, Role
from cognivex_api.modules.agents import memory
from cognivex_api.modules.agents.graph import END, Command, Graph
from cognivex_api.modules.agents.models import AgentRun
from cognivex_api.modules.agents.tools import (
    ROUTER_SPECS,
    SPECIALISTS,
    run_idempotent,
    validate_args,
)
from cognivex_api.modules.genai.gateway import Gateway
from cognivex_api.modules.genai.prompts import SYSTEM_GUARD
from cognivex_api.modules.genai.types import Message
from cognivex_api.modules.rag.service import IndexCache
from cognivex_api.modules.security import injection


@dataclass
class AgentContext:
    session: Session
    principal: Principal
    gateway: Gateway
    rag: IndexCache
    run_id: int


_VERBS = "escalate|forecast|show|find|check|what|how|open|tell|search"
SPLIT = re.compile(
    r"\s*(?:;|\band then\b|\bthen\b|\band also\b|\band\b(?=\s+(?:" + _VERBS + r")))\s*", re.I
)


def plan_goal(goal: str) -> list[str]:
    parts = [p.strip(" .,") for p in SPLIT.split(goal) if p and p.strip(" .,")]
    return parts[:5] or [goal]


def _recall(state: dict[str, Any], ctx: AgentContext) -> Command:
    risk = injection.scan(state["goal"])  # Phase 14: a flagged goal loses all side-effecting tools
    memories = memory.recall(ctx.session, ctx.principal.tenant_id, state["goal"])
    return Command({"memories": memories, "goal_risk": risk}, "plan")


def _plan(state: dict[str, Any], ctx: AgentContext) -> Command:
    tasks = [
        {"task": t, "agent": None, "tool": None, "status": "pending", "result": None}
        for t in plan_goal(state["goal"])
    ]
    return Command({"plan": tasks, "cursor": 0}, "route")


def _route(state: dict[str, Any], ctx: AgentContext) -> Command:
    plan, i = state["plan"], state["cursor"]
    r = ctx.gateway.complete(
        "tools",
        [Message("system", SYSTEM_GUARD), Message("user", plan[i]["task"])],
        tools=ROUTER_SPECS,
        use_cache=False,
    )
    agent = r.completion.tool_calls[0].name if r.completion.tool_calls else None
    plan = [dict(p) for p in plan]
    if agent is None:
        plan[i].update(status="unroutable", result="No specialist can handle this sub-task.")
        return Command(
            {"plan": plan, "cursor": i + 1}, "route" if i + 1 < len(plan) else "summarise"
        )
    plan[i]["agent"] = agent
    return Command({"plan": plan}, "act")


def _act(state: dict[str, Any], ctx: AgentContext) -> Command:
    plan, i = [dict(p) for p in state["plan"]], state["cursor"]
    step, tools = plan[i], SPECIALISTS[plan[i]["agent"]]
    allowed = {n: t for n, t in tools.items() if ctx.principal.role.rank >= t.min_role.rank}
    if not allowed:
        step.update(status="forbidden", result="Your role cannot use this specialist's tools.")
        return _advance(plan, i)
    if step["agent"] == "operations":
        name, args = "escalate_ticket", {"subject": step["task"][:120], "body": state["goal"]}
    elif step["agent"] == "knowledge":
        name, args = "search_knowledge", {"query": step["task"]}
    else:
        r = ctx.gateway.complete(
            "tools",
            [Message("system", SYSTEM_GUARD), Message("user", step["task"])],
            tools=[t.spec for t in allowed.values()],
            use_cache=False,
        )
        if not r.completion.tool_calls:
            step.update(status="no_tool", result=r.completion.text)
            return _advance(plan, i)
        name, args = r.completion.tool_calls[0].name, r.completion.tool_calls[0].arguments
    tool = allowed.get(name)
    if tool is not None and tool.side_effect and state.get("goal_risk", {}).get("injection"):
        # Not even offered for approval: an approver skimming a queue is a weak last line.
        step.update(
            status="blocked_injection",
            tool=name,
            result="Side effect refused: the goal was flagged as a prompt injection "
            f"{state['goal_risk']['signals']}",
        )
        return _advance(plan, i)
    if tool is None:
        step.update(status="forbidden", result=f"tool {name} not allowed")
        return _advance(plan, i)
    try:
        args = validate_args(tool.spec, args)
    except ValueError as exc:
        step.update(status="invalid_args", result=str(exc))
        return _advance(plan, i)
    step["tool"] = name
    key = f"run{ctx.run_id}-step{i}-{name}"
    if tool.requires_approval:
        decision = state.get("approvals", {}).get(key)
        if decision is None:
            return Command(
                {"plan": plan, "approval_key": key},
                interrupt=f"{name}({json.dumps(args)[:200]}) needs admin approval",
            )
        if decision == "rejected":
            step.update(status="rejected", result="An admin rejected this action.")
            return _advance(plan, i)
    if step["agent"] == "knowledge":
        result: Any = tool.fn(ctx.session, ctx.principal, args, ctx.rag)
    elif tool.side_effect:
        result = run_idempotent(ctx.session, ctx.principal, key, tool, args)
    else:
        result = tool.fn(ctx.session, ctx.principal, args)
    step.update(status="done", result=result)
    return _advance(plan, i)


def _advance(plan: list[dict[str, Any]], i: int) -> Command:
    return Command(
        {"plan": plan, "cursor": i + 1, "approval_key": None},
        "route" if i + 1 < len(plan) else "summarise",
    )


def _summarise(state: dict[str, Any], ctx: AgentContext) -> Command:
    lines = []
    for n, step in enumerate(state["plan"], 1):
        res = step["result"]
        text = json.dumps(res, default=str)[:300] if not isinstance(res, str) else res
        who = f"{step['agent'] or '-'}/{step['tool'] or '-'}"
        lines.append(f"{n}. [{who}] {step['task']}: {step['status']} - {text}")
    answer = "\n".join(lines)
    done = [s for s in state["plan"] if s["status"] == "done"]
    if done:
        memory.remember(
            ctx.session,
            ctx.principal.tenant_id,
            f"Goal '{state['goal']}' handled by "
            + ", ".join(f"{s['agent']}:{s['tool']}" for s in done),
            ctx.run_id,
        )
    return Command({"answer": answer}, END)


GRAPH = Graph(
    {"recall": _recall, "plan": _plan, "route": _route, "act": _act, "summarise": _summarise},
    start="recall",
)


def start_run(ctx_base: dict[str, Any], goal: str) -> AgentRun:
    session: Session = ctx_base["session"]
    principal: Principal = ctx_base["principal"]
    run = AgentRun(
        tenant_id=principal.tenant_id,
        actor_key_id=principal.key_id,
        goal=goal,
        status="running",
        next_node=None,
        state={"goal": goal, "approvals": {}, "actor_role": principal.role.value},
        steps=0,
    )
    session.add(run)
    session.commit()
    ctx = AgentContext(session, principal, ctx_base["gateway"], ctx_base["rag"], run.id)
    return GRAPH.execute(session, run, ctx)


def resume_run(ctx_base: dict[str, Any], run: AgentRun, approved: bool) -> AgentRun:
    key = run.state.get("approval_key")
    approvals = {**run.state.get("approvals", {}), key: "approved" if approved else "rejected"}
    run.state = {**run.state, "approvals": approvals, "pending_approval": None}
    # Resume with the REQUESTER's identity and role, not the approver's: approval unlocks one
    # action, it doesn't escalate the whole run to admin privileges.
    owner = Principal(run.tenant_id, run.actor_key_id, Role(run.state["actor_role"]))
    ctx = AgentContext(ctx_base["session"], owner, ctx_base["gateway"], ctx_base["rag"], run.id)
    return GRAPH.execute(ctx_base["session"], run, ctx)
