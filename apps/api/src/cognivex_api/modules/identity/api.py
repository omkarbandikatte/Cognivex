"""Browser accounts share the same tenant and actor IDs as service principals."""

import secrets
import time
from typing import Annotated, Any

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, EmailStr, Field, SecretStr, StringConstraints
from sqlalchemy import delete, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from cognivex_api.core.db import DbId, SessionDep
from cognivex_api.core.security import (
    Principal,
    PrincipalDep,
    Role,
    hash_api_key,
    require_role,
    throttle,
)
from cognivex_api.modules.audit.service import record
from cognivex_api.modules.identity.models import Account, ApiKey, Invitation, LoginSession, Tenant

router = APIRouter(prefix="/v1/auth", tags=["accounts"])
Admin = Annotated[Principal, Depends(require_role(Role.ADMIN))]
hasher = PasswordHasher()
dummy = hasher.hash(secrets.token_urlsafe(32))
TTL = 3600
Name = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, min_length=1, max_length=200, pattern=r"^[^\x00-\x1f]+$"
    ),
]


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Credentials(Input):
    email: EmailStr
    password: SecretStr = Field(min_length=1, max_length=256)


class Registration(Credentials):
    password: SecretStr = Field(min_length=12, max_length=256)
    organization: Name | None = None
    invitation: SecretStr | None = Field(default=None, max_length=128)


class Invite(Input):
    email: EmailStr
    role: Role


class Rename(Input):
    organization: Name
    previous: Name


class Edit(Input):
    role: Role
    active: bool
    revision: int = Field(ge=1, le=2147483647)


def limit(request: Request, email: str) -> None:
    throttle(request.app.state.auth_global, "passwords")
    throttle(request.app.state.auth_limit, hash_api_key(email))


def profile(session: Session, actor: ApiKey) -> dict[str, Any]:
    user = session.get(Account, actor.id)
    if not user:
        raise HTTPException(403, "Sign in with an email account")
    tenant = session.get_one(Tenant, actor.tenant_id)
    return dict(
        id=user.id, email=user.email, role=actor.role, organization=tenant.name, tenant_id=tenant.id
    )


def issue(request: Request, session: Session, actor: ApiKey) -> dict[str, Any]:
    now = int(time.time())
    sid = secrets.token_hex(32)
    session.execute(
        delete(LoginSession).where(LoginSession.account_id == actor.id, LoginSession.expires <= now)
    )
    session.add(LoginSession(id=sid, account_id=actor.id, expires=now + TTL))
    token = jwt.encode(
        dict(
            sub=str(actor.id), jti=sid, iat=now, exp=now + TTL, iss="cognivex", aud="cognivex-api"
        ),
        request.app.state.jwt_key,
        algorithm="HS256",
    )
    result = dict(access_token=token, expires_in=TTL, user=profile(session, actor))
    session.commit()
    return result


@router.post("/register", status_code=201)
def register(body: Registration, request: Request, session: SessionDep) -> dict[str, Any]:
    email = body.email.lower()
    limit(request, email)
    if bool(body.organization) == bool(body.invitation):
        raise HTTPException(422, "Provide either an organization name or an invitation code")
    password = hasher.hash(body.password.get_secret_value())
    try:
        if body.invitation:
            digest = hash_api_key(body.invitation.get_secret_value())
            # Only the transaction that removes the invitation can redeem it.
            invitation = session.execute(
                delete(Invitation)
                .where(
                    Invitation.digest == digest,
                    Invitation.email == email,
                    Invitation.expires > int(time.time()),
                )
                .returning(Invitation.tenant_id, Invitation.role)
            ).first()
            if not invitation:
                raise HTTPException(400, "Invalid or expired invitation")
            tenant_id, role = invitation
        else:
            tenant = Tenant(name=body.organization, slug=secrets.token_hex(12))
            session.add(tenant)
            session.flush()
            tenant_id, role = tenant.id, Role.ADMIN
        # No external key is issued for an interactive account.
        actor = ApiKey(
            tenant_id=tenant_id, name="account", key_hash=secrets.token_hex(32), role=role
        )
        session.add(actor)
        session.flush()
        session.add(Account(id=actor.id, email=email, password_hash=password))
        session.flush()
        return issue(request, session, actor)
    except IntegrityError:
        session.rollback()
        raise HTTPException(409, "An account already exists for this email") from None


@router.post("/login")
def login(body: Credentials, request: Request, session: SessionDep) -> dict[str, Any]:
    email = body.email.lower()
    limit(request, email)
    account = session.scalar(select(Account).where(Account.email == email))
    invalid = HTTPException(
        401, "Invalid email or password", headers={"WWW-Authenticate": "Bearer"}
    )
    try:
        hasher.verify(account.password_hash if account else dummy, body.password.get_secret_value())
    except VerifyMismatchError:
        raise invalid from None
    if not account:
        raise invalid
    # Serialize session creation against concurrent suspension.
    session.execute(update(ApiKey).where(ApiKey.id == account.id).values(active=ApiKey.active))
    actor = session.get_one(ApiKey, account.id)
    if not actor.active:
        raise invalid
    return issue(request, session, actor)


@router.get("/me")
def me(session: SessionDep, principal: PrincipalDep) -> dict[str, Any]:
    return profile(session, session.get_one(ApiKey, principal.key_id))


@router.post("/logout", status_code=204)
def logout(request: Request, session: SessionDep, principal: PrincipalDep) -> Response:
    sid = getattr(request.state, "session_id", None)
    if not sid:
        raise HTTPException(403, "A login session is required")
    session.execute(
        delete(LoginSession).where(
            LoginSession.id == sid, LoginSession.account_id == principal.key_id
        )
    )
    session.commit()
    return Response(status_code=204)


def lock_admin(session: Session, principal: Principal) -> None:
    # A tenant write serializes admin mutations on SQLite and PostgreSQL.
    session.execute(update(Tenant).where(Tenant.id == principal.tenant_id).values(name=Tenant.name))
    actor = session.get_one(ApiKey, principal.key_id, populate_existing=True)
    if not actor.active or actor.role != Role.ADMIN:
        raise HTTPException(403, "Administrator access required")


@router.patch("/organization", status_code=204)
def rename(body: Rename, session: SessionDep, principal: Admin) -> Response:
    lock_admin(session, principal)
    tenant = session.get_one(Tenant, principal.tenant_id)
    if tenant.name != body.previous:
        raise HTTPException(409, "Organization changed. Reload and try again.")
    tenant.name = body.organization
    record(session, principal, "organization.rename", f"tenant:{tenant.id}")
    session.commit()
    return Response(status_code=204)


@router.get("/members")
def members(session: SessionDep, principal: Admin) -> list[dict[str, Any]]:
    rows = session.execute(
        select(Account, ApiKey)
        .join(ApiKey, ApiKey.id == Account.id)
        .where(ApiKey.tenant_id == principal.tenant_id)
        .order_by(Account.email)
    )
    return [
        dict(id=u.id, email=u.email, role=a.role, active=a.active, revision=u.revision)
        for u, a in rows
    ]


@router.post("/invitations", status_code=201)
def invite(body: Invite, session: SessionDep, principal: Admin) -> dict[str, str]:
    lock_admin(session, principal)
    email = body.email.lower()
    if session.scalar(select(Account.id).where(Account.email == email)):
        raise HTTPException(409, "An account already exists for this email")
    session.execute(
        delete(Invitation).where(
            Invitation.tenant_id == principal.tenant_id, Invitation.email == email
        )
    )
    code = secrets.token_urlsafe(32)
    session.add(
        Invitation(
            digest=hash_api_key(code),
            tenant_id=principal.tenant_id,
            email=email,
            role=body.role,
            expires=int(time.time()) + 86400,
        )
    )
    record(session, principal, "account.invite", f"role:{body.role}")
    session.commit()
    return {"invitation": code}


@router.patch("/members/{member_id}", status_code=204)
def edit(member_id: DbId, body: Edit, session: SessionDep, principal: Admin) -> Response:
    lock_admin(session, principal)
    if member_id == principal.key_id:
        raise HTTPException(409, "You cannot change your own access")
    target = session.scalar(
        select(ApiKey)
        .join(Account)
        .where(ApiKey.tenant_id == principal.tenant_id, ApiKey.id == member_id)
    )
    if not target:
        raise HTTPException(404, "Member not found")
    user = session.get_one(Account, member_id)
    if user.revision != body.revision:
        raise HTTPException(409, "Member changed. Reload and try again.")
    user.revision += 1
    target.role, target.active = body.role, body.active
    session.execute(delete(LoginSession).where(LoginSession.account_id == member_id))
    record(session, principal, "account.update", f"account:{member_id}:{body.role}:{body.active}")
    session.commit()
    return Response(status_code=204)
