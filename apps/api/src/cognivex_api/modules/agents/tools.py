"""Agent tools grouped by specialist, with side-effect metadata.

Read-only tools run freely. Side-effecting tools declare `requires_approval` and are executed
through an idempotency ledger, so a retried or resumed step can never act twice.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from cognivex_api.core.security import Principal, Role
from cognivex_api.modules.agents.models import ToolExecution
from cognivex_api.modules.genai.tools import TOOLS as ANALYTICS_TOOLS
from cognivex_api.modules.genai.tools import validate_args
from cognivex_api.modules.genai.types import ToolSpec
from cognivex_api.modules.ingestion.pii import mask_pii
from cognivex_api.modules.rag.service import IndexCache
from cognivex_api.modules.text.models import SupportTicket


@dataclass(frozen=True)
class AgentTool:
    spec: ToolSpec
    fn: Callable[..., Any]
    min_role: Role = Role.ANALYST
    side_effect: bool = False
    requires_approval: bool = False


def search_knowledge(
    session: Session, principal: Principal, args: dict[str, Any], rag: IndexCache
) -> Any:
    hits = rag.get(session, principal.tenant_id).search(args["query"], principal.role, k=3)
    return [
        {"title": h.chunk.title, "heading": h.chunk.heading, "text": h.chunk.text[:240]}
        for h in hits
    ]


def escalate_ticket(session: Session, principal: Principal, args: dict[str, Any]) -> Any:
    ticket = SupportTicket(
        tenant_id=principal.tenant_id,
        subject=mask_pii(args["subject"])[:300],
        body=mask_pii(args["body"]),
        category="escalation",
        predicted_category="escalation",
    )
    session.add(ticket)
    session.flush()
    return {"ticket_id": ticket.id, "status": "escalated"}


def run_idempotent(
    session: Session, principal: Principal, key: str, tool: AgentTool, args: dict[str, Any]
) -> dict[str, Any]:
    existing = session.scalar(
        select(ToolExecution).where(
            ToolExecution.tenant_id == principal.tenant_id, ToolExecution.idempotency_key == key
        )
    )
    if existing is not None:
        return {**existing.result, "idempotent_replay": True}
    result = tool.fn(session, principal, args)
    session.add(
        ToolExecution(
            tenant_id=principal.tenant_id, idempotency_key=key, tool=tool.spec.name, result=result
        )
    )
    session.flush()
    return dict(result)


SPECIALISTS: dict[str, dict[str, AgentTool]] = {
    "analytics": {n: AgentTool(t.spec, t.fn, t.min_role) for n, t in ANALYTICS_TOOLS.items()},
    "knowledge": {
        "search_knowledge": AgentTool(
            ToolSpec(
                "search_knowledge",
                "Search company policies and documentation.",
                {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            ),
            search_knowledge,
            Role.VIEWER,
        )
    },
    "operations": {
        "escalate_ticket": AgentTool(
            ToolSpec(
                "escalate_ticket",
                "Escalate an issue by opening a high-priority support ticket.",
                {
                    "type": "object",
                    "properties": {"subject": {"type": "string"}, "body": {"type": "string"}},
                    "required": ["subject", "body"],
                },
            ),
            escalate_ticket,
            Role.ANALYST,
            side_effect=True,
            requires_approval=True,
        )
    },
}

ROUTER_SPECS = [
    ToolSpec(
        "analytics",
        "Numbers: revenue, sales, trend, growth, forecast, anomalies, spikes, months.",
        {"type": "object", "properties": {}},
    ),
    ToolSpec(
        "knowledge",
        "Policies and documentation: returns, refund, warranty, shipping, delivery, invoice, "
        "payment, password, portal, rules, how, what.",
        {"type": "object", "properties": {}},
    ),
    ToolSpec(
        "operations",
        "Actions: escalate, open a ticket, notify the team, raise a case, alert.",
        {"type": "object", "properties": {}},
    ),
]

__all__ = ["ROUTER_SPECS", "SPECIALISTS", "AgentTool", "run_idempotent", "validate_args"]
