"""Gateway wiring, per-tenant quotas and usage accounting."""

from datetime import UTC, datetime, timedelta

from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from cognivex_api.core.config import Settings
from cognivex_api.modules.genai.gateway import Gateway, GatewayResult
from cognivex_api.modules.genai.models import LLMCall
from cognivex_api.modules.genai.providers import OllamaProvider, Provider, RuleBasedProvider


def build_gateway(settings: Settings) -> Gateway:
    """Routing table: cheap/fast for extraction, best-available for chat, local rules as the
    last-resort fallback everywhere so the platform degrades instead of failing."""
    providers: dict[str, Provider] = {
        "local-rules": RuleBasedProvider(),
        "local-rules-large": RuleBasedProvider(
            name="local-rules-large", model="rules-v1-large", price_in=0.003, price_out=0.015
        ),
    }
    chat = ["local-rules-large", "local-rules"]
    if settings.ollama_url:  # pragma: no cover - optional local model server
        providers["ollama"] = OllamaProvider(settings.ollama_url, settings.ollama_model)
        chat = ["ollama", *chat]
    routes = {
        "default": ["local-rules", "local-rules-large"],
        "extract": ["local-rules", "local-rules-large"],
        "chat": chat,
        "tools": ["local-rules-large", "local-rules"],
    }
    return Gateway(providers, routes)


class QuotaExceededError(Exception):
    pass


def tokens_used_today(session: Session, tenant_id: int) -> int:
    since = datetime.now(UTC) - timedelta(days=1)
    total = session.scalar(
        select(func.coalesce(func.sum(LLMCall.input_tokens + LLMCall.output_tokens), 0)).where(
            LLMCall.tenant_id == tenant_id, LLMCall.created_at >= since
        )
    )
    return int(total or 0)


def check_quota(session: Session, tenant_id: int, budget: int) -> None:
    if tokens_used_today(session, tenant_id) >= budget:
        raise QuotaExceededError("daily LLM token budget exhausted")


def record_usage(session: Session, tenant_id: int, task: str, results: list[GatewayResult]) -> None:
    for r in results:
        c = r.completion
        session.add(
            LLMCall(
                tenant_id=tenant_id,
                task=task,
                provider=c.provider,
                model=c.model,
                input_tokens=0 if r.cached else c.usage.input_tokens,
                output_tokens=0 if r.cached else c.usage.output_tokens,
                cost_usd=r.cost_usd,
                latency_ms=round(r.latency_ms, 3),
                cached=r.cached,
            )
        )
    session.commit()


def usage_summary(session: Session, tenant_id: int) -> list[dict[str, object]]:
    rows = session.execute(
        select(
            LLMCall.provider,
            LLMCall.task,
            func.count(),
            func.sum(LLMCall.input_tokens),
            func.sum(LLMCall.output_tokens),
            func.sum(LLMCall.cost_usd),
            func.sum(func.cast(LLMCall.cached, LLMCall.input_tokens.type)),
            func.avg(LLMCall.latency_ms),
        )
        .where(LLMCall.tenant_id == tenant_id)
        .group_by(LLMCall.provider, LLMCall.task)
    ).all()
    return [
        {
            "provider": p,
            "task": t,
            "calls": n,
            "input_tokens": int(i or 0),
            "output_tokens": int(o or 0),
            "cost_usd": round(float(c or 0), 6),
            "cache_hits": int(h or 0),
            "avg_latency_ms": round(float(lat or 0), 2),
        }
        for p, t, n, i, o, c, h, lat in rows
    ]


class TicketExtraction(BaseModel):
    """Structured output schema: the contract the model must satisfy."""

    category: str = Field(
        json_schema_extra={"enum": ["billing", "delivery", "product_defect", "account"]}
    )
    sentiment: str = Field(json_schema_extra={"enum": ["negative", "positive", "neutral"]})
    urgent: bool
    references: list[str] = Field(description="order refs and SKUs mentioned")
    summary: str = Field(max_length=200)
