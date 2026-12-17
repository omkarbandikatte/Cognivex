"""API-key authentication and role-based access control (RBAC).

* Keys are random 32-byte tokens shown once at creation. Only the SHA-256 hash is stored, so a
  database leak doesn't reveal usable keys. A fast hash is fine here (unlike passwords) because
  the key has 256 bits of entropy and can't be brute-forced.
* Every request resolves to a `Principal` (tenant + role). All data access is filtered by
  `principal.tenant_id`. That's the tenant-isolation rule.
"""

import enum
import hashlib
import hmac
import secrets
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader
from sqlalchemy import select

from cognivex_api.core.db import SessionDep

KEY_PREFIX = "cvx_"


class Role(enum.StrEnum):
    VIEWER = "viewer"
    ANALYST = "analyst"
    ADMIN = "admin"

    @property
    def rank(self) -> int:
        return {"viewer": 0, "analyst": 1, "admin": 2}[self.value]


@dataclass(frozen=True)
class Principal:
    tenant_id: int
    key_id: int
    role: Role


def generate_api_key() -> str:
    return KEY_PREFIX + secrets.token_urlsafe(32)


def hash_api_key(raw: str) -> str:
    return hashlib.sha256(raw.encode()).hexdigest()


_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

_UNAUTHORIZED = HTTPException(
    status_code=status.HTTP_401_UNAUTHORIZED,
    detail="missing or invalid API key",
    headers={"WWW-Authenticate": "ApiKey"},
)


def get_principal(
    request: Request, session: SessionDep, raw_key: Annotated[str | None, Security(_api_key_header)]
) -> Principal:
    from cognivex_api.modules.identity.models import ApiKey

    if not raw_key or not raw_key.startswith(KEY_PREFIX):
        raise _UNAUTHORIZED
    digest = hash_api_key(raw_key)
    row = session.scalar(select(ApiKey).where(ApiKey.key_hash == digest, ApiKey.active))
    # compare_digest: constant-time comparison avoids timing side channels.
    if row is None or not hmac.compare_digest(row.key_hash, digest):
        raise _UNAUTHORIZED
    limiter = getattr(request.app.state, "rate_limiter", None)
    if limiter is not None:  # after authentication: limits are per key, not per IP
        ok, wait = limiter.allow(f"key:{row.id}")
        if not ok:
            raise HTTPException(
                status.HTTP_429_TOO_MANY_REQUESTS,
                "rate limit exceeded",
                headers={"Retry-After": str(max(1, round(wait)))},
            )
    return Principal(tenant_id=row.tenant_id, key_id=row.id, role=Role(row.role))


PrincipalDep = Annotated[Principal, Depends(get_principal)]


def require_role(minimum: Role):  # type: ignore[no-untyped-def]
    """Dependency factory: `Depends(require_role(Role.ANALYST))`."""

    def checker(principal: PrincipalDep) -> Principal:
        if principal.role.rank < minimum.rank:
            raise HTTPException(status.HTTP_403_FORBIDDEN, f"requires role '{minimum}'")
        return principal

    return checker
