from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from cognivex_api.core.db import Base
from cognivex_api.modules.identity.models import utcnow


class AuditEvent(Base):
    """Append-only record of who did what, HMAC hash-chained per tenant (Phase 14).

    hash_n = HMAC(key, hash_{n-1} | fields_n). Editing, deleting or reordering any row breaks
    every later link; without the key an attacker with database access can't recompute them.
    UNIQUE(tenant_id, prev_hash) makes a fork (two events claiming the same predecessor, e.g.
    from a concurrent write) fail loudly instead of silently branching the chain."""

    __tablename__ = "audit_events"
    __table_args__ = (UniqueConstraint("tenant_id", "prev_hash", name="uq_audit_chain_link"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    tenant_id: Mapped[int] = mapped_column(ForeignKey("tenants.id"), index=True)
    actor_key_id: Mapped[int | None] = mapped_column(ForeignKey("api_keys.id"))
    action: Mapped[str] = mapped_column(String(100))
    resource: Mapped[str] = mapped_column(String(200))
    request_id: Mapped[str] = mapped_column(String(64))
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    prev_hash: Mapped[str | None] = mapped_column(String(64))
    hash: Mapped[str | None] = mapped_column(String(64))
