"""Model registry: lifecycle stages, promotion and rollback.

candidate -> staging -> production -> archived. Exactly one production version per model
and tenant: promoting a new one archives the old one in the same transaction, and rollback
restores the most recently archived version. Serving code asks `serving_version()` instead of
"latest file on disk", so training a new model never silently changes production.
"""

from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from cognivex_api.core.model_store import ModelStore
from cognivex_api.modules.mlops.models import ModelVersion

STAGES = ("candidate", "staging", "production", "archived")
ALLOWED = {
    "candidate": {"staging", "production", "archived"},
    "staging": {"production", "archived"},
    "production": {"archived"},
    "archived": {"production"},
}
LINEAGE_KEYS = (
    "train_window",
    "test_window",
    "n_train",
    "n_test",
    "features",
    "algorithm",
    "seed",
    "sha256",
)


class RegistryError(Exception):
    pass


def register(
    session: Session, store: ModelStore, tenant_id: int, name: str, version: str, actor: int
) -> ModelVersion:
    meta = store.meta(tenant_id, name, version)  # raises ModelNotFoundError for unknown versions
    exists = session.scalar(
        select(ModelVersion).where(
            ModelVersion.tenant_id == tenant_id,
            ModelVersion.name == name,
            ModelVersion.version == version,
        )
    )
    if exists is not None:
        raise RegistryError(f"{name}:{version} is already registered")
    mv = ModelVersion(
        tenant_id=tenant_id,
        name=name,
        version=version,
        stage="candidate",
        metrics=meta.get("metrics", {}),
        lineage={k: meta[k] for k in LINEAGE_KEYS if k in meta},
        evidence=None,
        registered_by=actor,
        promoted_by=None,
    )
    session.add(mv)
    session.flush()
    return mv


def get(session: Session, tenant_id: int, name: str, version: str) -> ModelVersion:
    mv = session.scalar(
        select(ModelVersion).where(
            ModelVersion.tenant_id == tenant_id,
            ModelVersion.name == name,
            ModelVersion.version == version,
        )
    )
    if mv is None:
        raise LookupError(f"{name}:{version} is not registered")
    return mv


def production(session: Session, tenant_id: int, name: str) -> ModelVersion | None:
    return session.scalar(
        select(ModelVersion).where(
            ModelVersion.tenant_id == tenant_id,
            ModelVersion.name == name,
            ModelVersion.stage == "production",
        )
    )


def serving_version(session: Session, tenant_id: int, name: str) -> str | None:
    """The version serving traffic: the production one if a model is under registry control,
    otherwise None (callers fall back to the latest artefact, the pre-registry behaviour)."""
    mv = production(session, tenant_id, name)
    return mv.version if mv else None


def transition(
    session: Session,
    mv: ModelVersion,
    stage: str,
    actor: int,
    evidence: dict[str, Any] | None = None,
) -> None:
    if stage not in ALLOWED.get(mv.stage, set()):
        raise RegistryError(f"cannot move {mv.name}:{mv.version} from {mv.stage} to {stage}")
    if stage == "production":
        current = production(session, mv.tenant_id, mv.name)
        if current is not None:
            current.stage = "archived"
            session.flush()  # free the single production slot before taking it
        mv.promoted_by = actor
        if evidence is not None:
            mv.evidence = evidence
    mv.stage = stage
    session.flush()


def rollback(session: Session, tenant_id: int, name: str, actor: int) -> ModelVersion:
    archived = session.scalars(
        select(ModelVersion)
        .where(
            ModelVersion.tenant_id == tenant_id,
            ModelVersion.name == name,
            ModelVersion.stage == "archived",
            ModelVersion.promoted_by.is_not(None),
        )
        .order_by(ModelVersion.updated_at.desc(), ModelVersion.id.desc())
    ).first()
    if archived is None:
        raise RegistryError("no previously-served version to roll back to")
    transition(session, archived, "production", actor)
    return archived


def list_versions(session: Session, tenant_id: int, name: str | None = None) -> list[ModelVersion]:
    q = select(ModelVersion).where(ModelVersion.tenant_id == tenant_id)
    if name:
        q = q.where(ModelVersion.name == name)
    return list(session.scalars(q.order_by(ModelVersion.name, ModelVersion.id)))
