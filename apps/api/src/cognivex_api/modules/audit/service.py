from sqlalchemy.orm import Session

from cognivex_api.core.logging import request_id_var
from cognivex_api.core.security import Principal
from cognivex_api.modules.audit.models import AuditEvent


def record(session: Session, principal: Principal, action: str, resource: str) -> None:
    session.add(
        AuditEvent(
            tenant_id=principal.tenant_id,
            actor_key_id=principal.key_id,
            action=action,
            resource=resource,
            request_id=request_id_var.get(),
        )
    )
    session.commit()
