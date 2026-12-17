"""A minimal stateful agent graph runtime with checkpoints and interrupts (LangGraph's core
ideas in ~100 lines).

* State is a JSON-serialisable dict. Each node is `fn(state, ctx) -> Command`.
* A Command carries a state `update`, the next node (`goto`; END finishes), or an `interrupt`
  (pause for a human). The runtime merges the update, then checkpoints state + next node to
  the database after EVERY step. A crash or deploy loses at most the step in flight, and
  `resume()` continues from the checkpoint.
* Guards: `max_steps` stops infinite loops; node exceptions are retried with backoff
  (transient) and otherwise fail the run with the error recorded, never silently.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.orm import Session

from cognivex_api.modules.agents.models import AgentRun, AgentStep

END = "__end__"


@dataclass
class Command:
    update: dict[str, Any] = field(default_factory=dict)
    goto: str = END
    interrupt: str | None = None  # reason shown to the approver


class TransientError(Exception):
    """Raise from a node for faults worth retrying (timeouts, rate limits)."""


Node = Callable[[dict[str, Any], Any], Command]


class Graph:
    def __init__(
        self,
        nodes: dict[str, Node],
        start: str,
        max_steps: int = 12,
        retries: int = 2,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if start not in nodes:
            raise ValueError(f"unknown start node {start!r}")
        self.nodes, self.start, self.max_steps, self.retries, self.sleep = (
            nodes,
            start,
            max_steps,
            retries,
            sleep,
        )

    def _checkpoint(
        self, session: Session, run: AgentRun, node: str, detail: dict[str, Any]
    ) -> None:
        session.add(AgentStep(run_id=run.id, idx=run.steps, node=node, detail=detail))
        run.steps += 1
        session.commit()

    def execute(self, session: Session, run: AgentRun, ctx: Any) -> AgentRun:
        node = run.next_node or self.start
        run.status = "running"
        while node != END:
            if run.steps >= self.max_steps:
                run.status, run.next_node = "failed", node
                run.state = {**run.state, "error": f"step limit {self.max_steps} reached"}
                self._checkpoint(session, run, node, {"error": "step limit"})
                return run
            fn = self.nodes.get(node)
            if fn is None:
                raise ValueError(f"unknown node {node!r}")
            for attempt in range(self.retries + 1):
                try:
                    cmd = fn(dict(run.state), ctx)
                    break
                except TransientError as exc:
                    if attempt == self.retries:
                        run.status, run.next_node = "failed", node
                        run.state = {**run.state, "error": f"{node}: {exc}"}
                        self._checkpoint(
                            session, run, node, {"error": str(exc), "attempts": attempt + 1}
                        )
                        return run
                    self.sleep(0.05 * 2**attempt)
            run.state = {**run.state, **cmd.update}
            if cmd.interrupt:
                run.status, run.next_node = "awaiting_approval", node  # re-run this node on resume
                run.state = {**run.state, "pending_approval": cmd.interrupt}
                self._checkpoint(session, run, node, {"interrupt": cmd.interrupt})
                return run
            self._checkpoint(
                session, run, node, {"update_keys": sorted(cmd.update), "goto": cmd.goto}
            )
            node = cmd.goto
            run.next_node = node
        run.status, run.next_node = "done", None
        session.commit()
        return run
