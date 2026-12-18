import hashlib
import hmac
import threading
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from cognivex_api.core.config import DEV_SIGNING_KEY
from cognivex_api.core.logging import request_id_var
from cognivex_api.core.security import Principal
from cognivex_api.modules.audit.models import AuditEvent

GENESIS = "0" * 64
_key: bytes = DEV_SIGNING_KEY


def configure(key: bytes) -> None:
    """Called once by the app factory with the deployment's secret key."""
    global _key
    _key = key


def _canonical_time(at: datetime) -> str:
    # SQLite returns naive datetimes, Postgres aware ones: normalise to naive UTC text so the
    # digest computed at write time equals the one recomputed at verification time.
    if at.tzinfo is not None:
        at = at.astimezone(UTC).replace(tzinfo=None)
    return at.strftime("%Y-%m-%dT%H:%M:%S.%f")


def _digest(prev: str, e: AuditEvent) -> str:
    msg = "|".join(
        [
            prev,
            str(e.tenant_id),
            str(e.actor_key_id),
            e.action,
            e.resource,
            e.request_id,
            _canonical_time(e.at),
        ]
    )
    return hmac.new(_key, msg.encode(), hashlib.sha256).hexdigest()


# Appending to a hash chain is read-head-then-write: two writers must never read the same head.
# PostgreSQL: a transaction-scoped advisory lock per tenant serialises writers across processes
# and replicas, released at commit. Any database: a process lock (covers SQLite in dev/tests).
_append_lock = threading.Lock()
_ADVISORY_NAMESPACE = 0x434F47  # "COG": keeps our lock ids apart from other advisory users


def record(session: Session, principal: Principal, action: str, resource: str) -> None:
    with _append_lock:
        if session.get_bind().dialect.name == "postgresql":
            session.execute(
                text("SELECT pg_advisory_xact_lock(:ns, :tenant)"),
                {"ns": _ADVISORY_NAMESPACE, "tenant": principal.tenant_id},
            )
        _append(session, principal, action, resource)


def _append(session: Session, principal: Principal, action: str, resource: str) -> None:
    last = session.scalar(
        select(AuditEvent.hash)
        .where(AuditEvent.tenant_id == principal.tenant_id, AuditEvent.hash.is_not(None))
        .order_by(AuditEvent.id.desc())
        .limit(1)
    )
    prev = last or GENESIS
    event = AuditEvent(
        tenant_id=principal.tenant_id,
        actor_key_id=principal.key_id,
        action=action,
        resource=resource,
        request_id=request_id_var.get(),
        at=datetime.now(UTC),
    )
    event.prev_hash = prev
    event.hash = _digest(prev, event)
    session.add(event)
    session.commit()


def verify_chain(session: Session, tenant_id: int) -> dict[str, Any]:
    """Walk the tenant's chain in insertion order and recompute every link."""
    rows = session.scalars(
        select(AuditEvent)
        .where(AuditEvent.tenant_id == tenant_id, AuditEvent.hash.is_not(None))
        .order_by(AuditEvent.id)
    ).all()
    prev = GENESIS
    for i, e in enumerate(rows):
        if e.prev_hash != prev:
            return {
                "valid": False,
                "checked": i,
                "broken_at_id": e.id,
                "reason": "link mismatch (row missing or reordered)",
            }
        if not hmac.compare_digest(_digest(prev, e), e.hash or ""):
            return {"valid": False, "checked": i, "broken_at_id": e.id, "reason": "content altered"}
        prev = e.hash or ""
    return {"valid": True, "checked": len(rows), "head": prev}
