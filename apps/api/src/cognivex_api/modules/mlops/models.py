from datetime import datetime
from typing import Any

from sqlalchemy import JSON, DateTime, ForeignKey, Index, Integer, String, UniqueConstraint, text
from sqlalchemy.orm import Mapped, mapped_column

from cognivex_api.core.db import Base
from cognivex_api.modules.identity.models import utcnow


class ModelVersion(Base):
    """Registry entry for an artefact in the model store: lifecycle stage plus lineage.

    The artefact itself stays in the (checksummed) store; the registry answers "which
    version is serving, who promoted it, on what evidence, and what was it trained on?"."""

    __tablename__ = "model_versions"
    __table_args__ = (
        UniqueConstraint("tenant_id", "name", "version", name="uq_model_version"),
        # At most ONE production version per (tenant, model), enforced by the database itself:
        # a partial unique index only covers rows where stage = 'production'. Application
        # checks alone race when two promotions run concurrently.
        Index(
            "uq_one_production",
            "tenant_id",
            "name",
            unique=True,
            sqlite_where=text("stage = 'production'"),
            postgresql_where=text("stage = 'production'"),
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    tenant_id: Mapped[int] = mapped_column(ForeignKey("tenants.id"), index=True)
    name: Mapped[str] = mapped_column(String(64))
    version: Mapped[str] = mapped_column(String(40))
    stage: Mapped[str] = mapped_column(String(20))  # candidate | staging | production | archived
    metrics: Mapped[dict[str, Any]] = mapped_column(JSON)
    lineage: Mapped[dict[str, Any]] = mapped_column(JSON)
    evidence: Mapped[dict[str, Any] | None] = mapped_column(JSON)  # promotion gate report
    registered_by: Mapped[int] = mapped_column(Integer)
    promoted_by: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )
