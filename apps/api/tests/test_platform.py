from decimal import Decimal

from fastapi.testclient import TestClient
from sqlalchemy import func, select

from cognivex_api.modules.audit.models import AuditEvent
from cognivex_api.modules.warehouse.models import Order, OrderLine
from cognivex_api.modules.warehouse.seed import SeededTenant

URL = "/v1/insights/revenue-trend"


def test_health_and_ready(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").json() == {"status": "ready"}


def test_request_id_header_is_returned(client: TestClient) -> None:
    r = client.get("/health", headers={"x-request-id": "abc123"})
    assert r.headers["x-request-id"] == "abc123"
    # Unsafe incoming ids are replaced, not echoed (log/header injection).
    r = client.get("/health", headers={"x-request-id": "bad id\r\n"})
    assert r.headers["x-request-id"] != "bad id\r\n"


def test_missing_and_invalid_keys_are_401(client: TestClient) -> None:
    assert client.get(URL).status_code == 401
    assert client.get(URL, headers={"X-API-Key": "cvx_not-a-real-key"}).status_code == 401
    assert client.get(URL, headers={"X-API-Key": "garbage"}).status_code == 401


def test_viewer_is_forbidden(client: TestClient, tenants: dict[str, SeededTenant]) -> None:
    r = client.get(URL, headers={"X-API-Key": tenants["helio"].keys["viewer"]})
    assert r.status_code == 403


def test_revenue_trend_matches_raw_sql(
    client: TestClient, tenants: dict[str, SeededTenant]
) -> None:
    helio = tenants["helio"]
    body = client.get(URL, headers={"X-API-Key": helio.keys["analyst"]}).json()
    assert len(body["months"]) == 24
    assert body["months"][0]["month"] == "2024-01"
    # Synthetic data grows ~2%/month, so the fitted trend must be upward.
    assert body["slope_per_month"] > 0
    assert 0.0 <= body["r_squared"] <= 1.0

    session = client.app.state.session_factory()  # type: ignore[attr-defined]
    with session:
        total = session.scalar(
            select(func.sum(OrderLine.quantity * OrderLine.unit_price)).where(
                OrderLine.tenant_id == helio.tenant_id
            )
        )
    api_total = sum(m["revenue"] for m in body["months"])
    assert abs(Decimal(str(api_total)) - Decimal(total)) < Decimal("0.5")


def test_tenant_isolation(client: TestClient, tenants: dict[str, SeededTenant]) -> None:
    helio = client.get(URL, headers={"X-API-Key": tenants["helio"].keys["analyst"]}).json()
    orbit = client.get(URL, headers={"X-API-Key": tenants["orbit"].keys["analyst"]}).json()
    assert helio["months"] != orbit["months"]
    session = client.app.state.session_factory()  # type: ignore[attr-defined]
    with session:
        orbit_orders = session.scalar(
            select(func.count()).where(Order.tenant_id == tenants["orbit"].tenant_id)
        )
    assert sum(m["orders"] for m in orbit["months"]) == orbit_orders


def test_date_filter_and_validation(client: TestClient, tenants: dict[str, SeededTenant]) -> None:
    h = {"X-API-Key": tenants["helio"].keys["admin"]}
    body = client.get(URL, params={"start": "2025-01-01", "end": "2025-06-30"}, headers=h).json()
    assert [m["month"] for m in body["months"]] == [f"2025-0{i}" for i in range(1, 7)]
    bad = client.get(URL, params={"start": "2025-06-01", "end": "2025-01-01"}, headers=h)
    assert bad.status_code == 422


def test_reads_are_audited(client: TestClient, tenants: dict[str, SeededTenant]) -> None:
    session = client.app.state.session_factory()  # type: ignore[attr-defined]
    with session:
        before = session.scalar(select(func.count()).select_from(AuditEvent)) or 0
    client.get(URL, headers={"X-API-Key": tenants["helio"].keys["analyst"]})
    with session:
        after = session.scalar(select(func.count()).select_from(AuditEvent)) or 0
        last = session.scalars(select(AuditEvent).order_by(AuditEvent.id.desc())).first()
    assert after == before + 1
    assert last is not None and last.action == "insights.revenue_trend.read"
