from pathlib import Path

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from sqlalchemy import create_engine

from cognivex_api import models  # noqa: F401
from cognivex_api.core.config import get_settings
from cognivex_api.core.db import Base

API_DIR = Path(__file__).resolve().parents[1]


def test_migrations_match_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Upgrading to head must produce exactly the schema the ORM models describe."""
    url = f"sqlite:///{tmp_path / 'mig.db'}"
    monkeypatch.setenv("COGNIVEX_DATABASE_URL", url)
    get_settings.cache_clear()
    try:
        cfg = Config(str(API_DIR / "alembic.ini"))
        cfg.attributes["configure_logger"] = False  # keep pytest's logging intact
        command.upgrade(cfg, "head")
        with create_engine(url).connect() as conn:
            diff = compare_metadata(MigrationContext.configure(conn), Base.metadata)
        assert diff == []
    finally:
        get_settings.cache_clear()
