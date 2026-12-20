from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from cognivex_api.core.config import Settings
from cognivex_api.core.db import Base
from cognivex_api.main import create_app
from cognivex_api.modules.identity.models import Account, Tenant

ROOT = "/v1/auth/"
CREDS = {"email": "Owner@example.com", "password": "long-secure-test-pass"}
NEW = {**CREDS, "organization": "Example"}


@pytest.fixture
def web(tmp_path: Path) -> TestClient:
    app = create_app(
        Settings(
            env="test",
            database_url=f"sqlite:///{tmp_path / 'test.db'}",
            model_dir=str(tmp_path / "models"),
        )
    )
    Base.metadata.create_all(app.state.engine)
    return TestClient(app)


def auth(token: str) -> dict[str, str]:
    return {"Authorization": "Bearer " + token}


def test_sessions(web: TestClient) -> None:
    r = web.post(ROOT + "register", json=NEW)
    assert r.status_code == 201, r.text
    token = r.json()["access_token"]
    h = auth(token)
    assert web.get(ROOT + "me", headers=h).json()["role"] == "admin"
    assert web.get(ROOT + "me", headers=auth(token + "bad")).status_code == 401
    assert web.get("/v1/insights/revenue-trend", headers=h).status_code == 200
    assert web.post(ROOT + "logout", headers=h).status_code == 204
    assert web.get(ROOT + "me", headers=h).status_code == 401
    assert web.post(ROOT + "login", json=CREDS).status_code == 200
    assert web.post(ROOT + "login", json={**CREDS, "password": "wrong"}).status_code == 401
    invalid = web.post(ROOT + "register", json={**NEW, "password": "short-pass"})
    assert invalid.status_code == 422 and "short-pass" not in invalid.text
    with web.app.state.session_factory() as session:  # type: ignore[attr-defined]
        assert session.scalar(select(Account.password_hash)).startswith("$argon2id$")


def test_concurrent_registration(web: TestClient) -> None:
    with ThreadPoolExecutor(2) as pool:
        codes = list(
            pool.map(
                lambda email: web.post(ROOT + "register", json={**NEW, "email": email}).status_code,
                ["a@example.com", "A@example.com"],
            )
        )
    assert sorted(codes) == [201, 409]
    with web.app.state.session_factory() as session:  # type: ignore[attr-defined]
        assert session.scalar(select(func.count(Tenant.id))) == 1


def test_members(web: TestClient) -> None:
    owner = auth(web.post(ROOT + "register", json=NEW).json()["access_token"])
    other = auth(
        web.post(ROOT + "register", json={**NEW, "email": "other@example.com"}).json()[
            "access_token"
        ]
    )
    invite = web.post(
        ROOT + "invitations", headers=owner, json={"email": "viewer@example.com", "role": "viewer"}
    )
    assert invite.status_code == 201, invite.text
    member = {**CREDS, "email": "viewer@example.com", **invite.json()}
    with ThreadPoolExecutor(2) as pool:
        responses = list(pool.map(lambda _: web.post(ROOT + "register", json=member), range(2)))
    assert sorted(r.status_code for r in responses) == [201, 400]
    result = next(r.json() for r in responses if r.status_code == 201)
    viewer = auth(result["access_token"])
    assert web.get(ROOT + "members", headers=viewer).status_code == 403
    assert web.get("/v1/insights/revenue-trend", headers=viewer).status_code == 403
    assert len(web.get(ROOT + "members", headers=owner).json()) == 2
    url = ROOT + "members/" + str(result["user"]["id"])
    edit = {"active": False, "role": "viewer", "revision": 1}
    assert web.patch(url, json=edit, headers=other).status_code == 404
    with ThreadPoolExecutor(2) as pool:
        codes = list(
            pool.map(lambda _: web.patch(url, json=edit, headers=owner).status_code, range(2))
        )
    assert sorted(codes) == [204, 409]
    assert web.get(ROOT + "me", headers=viewer).status_code == 401
    assert (
        web.patch(
            ROOT + "organization",
            headers=owner,
            json={"organization": "New", "previous": "Example"},
        ).status_code
        == 204
    )
    assert web.get(ROOT + "me", headers=owner).json()["organization"] == "New"


def test_throttle(web: TestClient) -> None:
    for _ in range(9):
        r = web.post(ROOT + "login", json=CREDS)
    assert r.status_code == 429 and int(r.headers["retry-after"]) > 0
