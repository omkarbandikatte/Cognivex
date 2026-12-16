from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from cognivex_api.core.config import Settings
from cognivex_api.core.db import Base
from cognivex_api.main import create_app
from cognivex_api.modules.warehouse.seed import SeededTenant, seed_demo


@pytest.fixture(scope="session")
def app_and_tenants() -> Iterator[tuple[TestClient, dict[str, SeededTenant]]]:
    app = create_app(Settings(env="test", database_url="sqlite:///:memory:", log_json=False))
    Base.metadata.create_all(app.state.engine)
    with app.state.session_factory() as session:
        tenants = {t.slug: t for t in seed_demo(session)}
        session.commit()
    with TestClient(app) as client:
        yield client, tenants


@pytest.fixture
def client(app_and_tenants: tuple[TestClient, dict[str, SeededTenant]]) -> TestClient:
    return app_and_tenants[0]


@pytest.fixture
def tenants(
    app_and_tenants: tuple[TestClient, dict[str, SeededTenant]],
) -> dict[str, SeededTenant]:
    return app_and_tenants[1]
