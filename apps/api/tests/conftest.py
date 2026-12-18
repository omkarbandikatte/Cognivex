import os
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from cognivex_api.core.config import Settings
from cognivex_api.core.db import Base
from cognivex_api.main import create_app
from cognivex_api.modules.warehouse.seed import SeededTenant, seed_demo


@pytest.fixture(scope="session")
def app_and_tenants(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[tuple[TestClient, dict[str, SeededTenant]]]:
    # Default: in-memory SQLite (fast). Set COGNIVEX_TEST_DATABASE_URL to run the same suite
    # against PostgreSQL, e.g. postgresql+psycopg://cognivex:...@localhost:55432/cognivex_test
    # (the database is wiped first: never point this at data you want to keep).
    database_url = os.environ.get("COGNIVEX_TEST_DATABASE_URL", "sqlite:///:memory:")
    settings = Settings(
        env="test",
        rate_limit_per_minute=0,  # the suite fires thousands of requests; limiter tested separately
        database_url=database_url,
        log_json=False,
        model_dir=str(tmp_path_factory.mktemp("models")),
    )
    app = create_app(settings)
    if not database_url.startswith("sqlite"):
        Base.metadata.drop_all(app.state.engine)
    Base.metadata.create_all(app.state.engine)
    with app.state.session_factory() as session:
        tenants = {t.slug: t for t in seed_demo(session)}
        session.commit()
    with TestClient(app) as client:
        yield client, tenants


@pytest.fixture(scope="session")
def client(app_and_tenants: tuple[TestClient, dict[str, SeededTenant]]) -> TestClient:
    return app_and_tenants[0]


@pytest.fixture(scope="session")
def tenants(
    app_and_tenants: tuple[TestClient, dict[str, SeededTenant]],
) -> dict[str, SeededTenant]:
    return app_and_tenants[1]
