from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from cognivex_api.core.db import Base
from cognivex_api.modules.identity.models import utcnow


class BanditExperiment(Base):
    """An online experiment (e.g. which promotion banner to show) run by Thompson sampling."""

    __tablename__ = "bandit_experiments"
    __table_args__ = (UniqueConstraint("tenant_id", "name", name="uq_bandit_experiment_name"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    tenant_id: Mapped[int] = mapped_column(ForeignKey("tenants.id"), index=True)
    name: Mapped[str] = mapped_column(String(80))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class BanditArm(Base):
    """Sufficient statistics of a Beta-Bernoulli posterior: successes and failures."""

    __tablename__ = "bandit_arms"
    __table_args__ = (UniqueConstraint("experiment_id", "name", name="uq_bandit_arm_name"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    experiment_id: Mapped[int] = mapped_column(ForeignKey("bandit_experiments.id"), index=True)
    name: Mapped[str] = mapped_column(String(80))
    successes: Mapped[int] = mapped_column(Integer, default=0)
    failures: Mapped[int] = mapped_column(Integer, default=0)
