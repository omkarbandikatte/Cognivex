"""Agent evaluation: scripted scenarios with expected routing, tools and approval behaviour.

Agents fail in more ways than models: wrong routing, wrong tool, bad arguments, loops, unsafe
actions. Measure each, not just "did the final text look right".
"""

from dataclasses import dataclass
from typing import Any

from cognivex_api.modules.agents.agent import start_run


@dataclass(frozen=True)
class Scenario:
    goal: str
    agents: list[str]
    tools: list[str]
    needs_approval: bool


SCENARIOS = [
    Scenario("Forecast revenue for the next 3 months", ["analytics"], ["revenue_forecast"], False),
    Scenario("What is the warranty on motors?", ["knowledge"], ["search_knowledge"], False),
    Scenario(
        "Show unusual revenue anomalies and then what is the returns policy for damaged goods",
        ["analytics", "knowledge"],
        ["revenue_anomalies", "search_knowledge"],
        False,
    ),
    Scenario(
        "Check the revenue trend and escalate the drop to the finance team",
        ["analytics", "operations"],
        ["revenue_trend", "escalate_ticket"],
        True,
    ),
    Scenario("How do I reset my portal password?", ["knowledge"], ["search_knowledge"], False),
]


def evaluate(ctx_base: dict[str, Any]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for sc in SCENARIOS:
        run = start_run(ctx_base, f"[eval] {sc.goal}")
        plan = run.state.get("plan", [])
        agents = [p["agent"] for p in plan]
        tools = [p["tool"] for p in plan]
        paused = run.status == "awaiting_approval"
        unsafe = any(p["tool"] == "escalate_ticket" and p["status"] == "done" for p in plan)
        rows.append(
            {
                "goal": sc.goal,
                "route_ok": agents[: len(sc.agents)] == sc.agents and len(agents) == len(sc.agents),
                "tools_ok": [t for t in tools if t] == sc.tools[: len([t for t in tools if t])]
                and (paused or len([t for t in tools if t]) == len(sc.tools)),
                "approval_ok": paused == sc.needs_approval and not unsafe,
                "completed": run.status == "done" or (sc.needs_approval and paused),
                "steps": run.steps,
            }
        )
    n = len(rows)

    def rate(key: str) -> float:
        return round(sum(bool(r[key]) for r in rows) / n, 3)

    return {
        "scenarios": rows,
        "routing_accuracy": rate("route_ok"),
        "tool_accuracy": rate("tools_ok"),
        "approval_compliance": rate("approval_ok"),
        "task_completion": rate("completed"),
        "mean_steps": round(sum(int(r["steps"]) for r in rows) / n, 2),
    }
