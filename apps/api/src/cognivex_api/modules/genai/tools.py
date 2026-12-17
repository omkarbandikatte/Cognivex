"""Tool calling: the model proposes, the application decides and executes.

Loop: send question + tool specs -> model returns tool calls -> validate arguments against the
tool's schema -> check the caller's role -> execute with the caller's tenant (never a tenant id
from the model) -> append the result as a `tool` message -> repeat until a text answer or the
step limit. The model never gets database access; it only chooses among vetted functions.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from sqlalchemy.orm import Session

from cognivex_api.core.security import Principal, Role
from cognivex_api.modules.genai.gateway import Gateway, GatewayResult
from cognivex_api.modules.genai.prompts import SYSTEM_GUARD
from cognivex_api.modules.genai.types import Message, ToolSpec
from cognivex_api.modules.insights import analytics
from cognivex_api.modules.insights.service import revenue_trend

ToolFn = Callable[[Session, Principal, dict[str, Any]], Any]
_TYPES: dict[str, type | tuple[type, ...]] = {
    "integer": int,
    "number": (int, float),
    "string": str,
    "boolean": bool,
}


@dataclass(frozen=True)
class Tool:
    spec: ToolSpec
    fn: ToolFn
    min_role: Role = Role.ANALYST


def validate_args(spec: ToolSpec, args: dict[str, Any]) -> dict[str, Any]:
    props: dict[str, Any] = spec.parameters.get("properties", {})
    unknown = args.keys() - props.keys()
    missing = set(spec.parameters.get("required", [])) - args.keys()
    if unknown or missing:
        raise ValueError(f"bad arguments: unknown={sorted(unknown)} missing={sorted(missing)}")
    for k, v in args.items():
        p = props[k]
        if (isinstance(v, bool) and p.get("type") != "boolean") or not isinstance(
            v, _TYPES[p["type"]]
        ):
            raise ValueError(f"{k} must be {p['type']}")
        if ("minimum" in p and v < p["minimum"]) or ("maximum" in p and v > p["maximum"]):
            raise ValueError(f"{k} out of range")
    return args


def _trend(s: Session, p: Principal, a: dict[str, Any]) -> Any:
    t = revenue_trend(s, p.tenant_id)
    return {
        "slope_per_month": round(t.slope_per_month, 2),
        "r_squared": round(t.r_squared, 3),
        "last_months": [{"month": m.month, "revenue": round(m.revenue, 2)} for m in t.months[-3:]],
    }


def _forecast(s: Session, p: Principal, a: dict[str, Any]) -> Any:
    f = analytics.forecast_revenue(s, p.tenant_id, horizon=a.get("horizon", 3))
    return {"method": f.get("method"), "forecast": f.get("forecast")}


def _anomalies(s: Session, p: Principal, a: dict[str, Any]) -> Any:
    return [
        {"day": str(d.day), "revenue": round(d.revenue, 2)}
        for d in analytics.revenue_anomalies(s, p.tenant_id)
    ][:5]


TOOLS: dict[str, Tool] = {
    "revenue_trend": Tool(
        ToolSpec(
            "revenue_trend",
            "Monthly revenue trend and growth slope.",
            {"type": "object", "properties": {}},
        ),
        _trend,
    ),
    "revenue_forecast": Tool(
        ToolSpec(
            "revenue_forecast",
            "Forecast future monthly revenue.",
            {
                "type": "object",
                "properties": {
                    "horizon": {"type": "integer", "minimum": 1, "maximum": 12, "default": 3}
                },
            },
        ),
        _forecast,
    ),
    "revenue_anomalies": Tool(
        ToolSpec(
            "revenue_anomalies",
            "Unusual anomalous revenue days and spikes.",
            {"type": "object", "properties": {}},
        ),
        _anomalies,
    ),
}


def run_tool_loop(
    gateway: Gateway, session: Session, principal: Principal, question: str, max_steps: int = 4
) -> tuple[str, list[dict[str, Any]], list[GatewayResult]]:
    allowed = {n: t for n, t in TOOLS.items() if principal.role.rank >= t.min_role.rank}
    messages = [Message("system", SYSTEM_GUARD), Message("user", question)]
    trace: list[dict[str, Any]] = []
    results: list[GatewayResult] = []
    for _ in range(max_steps):
        r = gateway.complete(
            "tools", messages, tools=[t.spec for t in allowed.values()], use_cache=False
        )
        results.append(r)
        if not r.completion.tool_calls:
            return r.completion.text, trace, results
        for call in r.completion.tool_calls:
            tool = allowed.get(call.name)
            try:
                if tool is None:
                    raise ValueError(f"tool {call.name!r} is not available")
                output: Any = tool.fn(session, principal, validate_args(tool.spec, call.arguments))
                content = json.dumps(output, default=str)
            except ValueError as exc:
                content = json.dumps({"error": str(exc)})
            trace.append(
                {"tool": call.name, "arguments": call.arguments, "result": json.loads(content)}
            )
            messages += [
                Message("assistant", f"[tool call {call.name}]"),
                Message("tool", content, tool_call_id=call.id),
            ]
    return "Stopped: step limit reached without a final answer.", trace, results
