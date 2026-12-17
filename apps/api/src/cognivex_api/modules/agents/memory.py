"""Agent memory.

* Short-term: the run's own state (plan, results) plus the context-window budgeting from
  Phase 07 when messages are sent to a model.
* Long-term: facts saved at the end of a run, recalled in later runs by BM25 relevance to the
  new goal. Memory is per tenant (never shared), bounded, and stores *conclusions*, not raw
  customer data. Production systems add embeddings, decay/TTL and user-visible deletion.
"""

from sqlalchemy import select
from sqlalchemy.orm import Session

from cognivex_api.modules.agents.models import AgentMemory
from cognivex_api.modules.ingestion.pii import mask_pii
from cognivex_ml.retrieval import BM25

MAX_MEMORIES = 200


def remember(session: Session, tenant_id: int, text: str, run_id: int | None) -> None:
    session.add(AgentMemory(tenant_id=tenant_id, text=mask_pii(text)[:1000], source_run_id=run_id))
    session.flush()
    ids = list(
        session.scalars(
            select(AgentMemory.id)
            .where(AgentMemory.tenant_id == tenant_id)
            .order_by(AgentMemory.id.desc())
            .offset(MAX_MEMORIES)
        )
    )
    for old in ids:  # bounded: forget the oldest beyond the cap
        session.delete(session.get(AgentMemory, old))


def recall(session: Session, tenant_id: int, query: str, k: int = 3) -> list[str]:
    rows = list(session.scalars(select(AgentMemory.text).where(AgentMemory.tenant_id == tenant_id)))
    if not rows:
        return []
    return [rows[i] for i, s in BM25().fit(rows).search(query, k) if s > 0]
