from sqlalchemy.orm import Session

from cognivex_api.core.security import Role, generate_api_key, hash_api_key
from cognivex_api.modules.identity.models import ApiKey, Tenant


def create_tenant(session: Session, slug: str, name: str) -> Tenant:
    tenant = Tenant(slug=slug, name=name)
    session.add(tenant)
    session.flush()
    return tenant


def issue_api_key(session: Session, tenant: Tenant, name: str, role: Role) -> str:
    """Create a key and return the raw value. It is never stored or retrievable again."""
    raw = generate_api_key()
    session.add(ApiKey(tenant_id=tenant.id, name=name, key_hash=hash_api_key(raw), role=role))
    session.flush()
    return raw
