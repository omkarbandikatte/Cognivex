from datetime import date

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from cognivex_api.modules.ingestion.pii import luhn_valid, mask_pii
from cognivex_api.modules.ingestion.stream import detect, simulate_stream
from cognivex_api.modules.warehouse.models import Customer, Order, Product
from cognivex_api.modules.warehouse.seed import SeededTenant

URL = "/v1/ingestion/orders"


def _refs(client: TestClient, tenant_id: int) -> tuple[str, str]:
    with client.app.state.session_factory() as s:  # type: ignore[attr-defined]
        cust = s.scalar(select(Customer.name).where(Customer.tenant_id == tenant_id))
        sku = s.scalar(select(Product.sku).where(Product.tenant_id == tenant_id))
    assert cust and sku
    return cust, sku


def _csv(cust: str, sku: str) -> bytes:
    rows = [
        "external_ref,customer_name,product_sku,quantity,unit_price,order_date,notes",
        f"EXT-1,{cust},{sku},2,10.50,2025-03-01,call me at jane@example.com",
        f"EXT-1,{cust},{sku},1,99.00,2025-03-01,",  # second line of the same order
        f"EXT-2,{cust},{sku.lower()},3,5.00,15/03/2025,card 4111 1111 1111 1111",
        f"EXT-2,{cust},{sku.lower()},3,5.00,15/03/2025,card 4111 1111 1111 1111",  # duplicate
        f"EXT-3,{cust},{sku},-1,5.00,2025-03-02,",  # bad quantity
        f"EXT-4,Nobody Ltd,{sku},1,5.00,2025-03-02,",  # unknown customer
        f"EXT-5,{cust},{sku},1,5.00,2999-01-01,",  # future date
        f"EXT-6,{cust},{sku},1,abc,2025-03-02,",  # bad price
    ]
    return ("\n".join(rows) + "\n").encode()


def test_upload_validates_masks_and_loads(
    client: TestClient, tenants: dict[str, SeededTenant]
) -> None:
    orbit = tenants["orbit"]
    cust, sku = _refs(client, orbit.tenant_id)
    h = {"X-API-Key": orbit.keys["analyst"]}
    r = client.post(URL, files={"file": ("orders.csv", _csv(cust, sku), "text/csv")}, headers=h)
    assert r.status_code == 201, r.text
    rep = r.json()["report"]
    assert r.json()["status"] == "completed_with_rejections"
    assert rep["rows_received"] == 8
    assert rep["duplicate_rows_dropped"] == 1
    assert rep["rows_rejected"] == 4
    assert rep["orders_loaded"] == 2 and rep["lines_loaded"] == 3
    assert rep["pii_fields_masked"] == 2
    reasons = " | ".join(x["reason"] for x in rep["rejections"])
    for expected in ("quantity", "unknown customer", "future", "unit_price"):
        assert expected in reasons

    with client.app.state.session_factory() as s:  # type: ignore[attr-defined]
        notes = s.scalar(select(Order.notes).where(Order.external_ref == "EXT-1"))
        assert notes == "call me at [EMAIL]"
        d = s.scalar(select(Order.order_date).where(Order.external_ref == "EXT-2"))
        assert d == date(2025, 3, 15)

    # Idempotent: the same upload again loads nothing new.
    again = client.post(URL, files={"file": ("o.csv", _csv(cust, sku), "text/csv")}, headers=h)
    assert again.json()["report"]["orders_loaded"] == 0
    assert again.json()["report"]["orders_skipped_existing"] == 2

    run_id = r.json()["id"]
    assert client.get(f"/v1/ingestion/runs/{run_id}", headers=h).status_code == 200
    other = {"X-API-Key": tenants["helio"].keys["admin"]}
    assert client.get(f"/v1/ingestion/runs/{run_id}", headers=other).status_code == 404


def test_bad_files_are_rejected(client: TestClient, tenants: dict[str, SeededTenant]) -> None:
    h = {"X-API-Key": tenants["orbit"].keys["analyst"]}
    r = client.post(URL, files={"file": ("x.csv", b"a,b\n1,2\n", "text/csv")}, headers=h)
    assert r.status_code == 422 and "missing required columns" in r.json()["detail"]
    viewer = {"X-API-Key": tenants["orbit"].keys["viewer"]}
    assert (
        client.post(URL, files={"file": ("x.csv", b"a\n", "text/csv")}, headers=viewer).status_code
        == 403
    )
    big = b"x" * (5 * 1024 * 1024 + 10)
    assert (
        client.post(URL, files={"file": ("x.csv", big, "text/csv")}, headers=h).status_code == 413
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("mail a.b@corp.co.uk now", "mail [EMAIL] now"),
        ("card 4111-1111-1111-1111", "card [CARD]"),
        ("order 1234567890123 ok", "order 1234567890123 ok"),  # fails Luhn: not a card
        ("ring +44 20 7946 0958", "ring [PHONE]"),
        ("nothing here", "nothing here"),
    ],
)
def test_mask_pii(text: str, expected: str) -> None:
    assert mask_pii(text) == expected


def test_luhn() -> None:
    assert luhn_valid("4111111111111111")
    assert not luhn_valid("4111111111111112")


def test_stream_detects_injected_spikes() -> None:
    alerts = detect(simulate_stream(spikes=(200, 450)))
    assert {a.minute for a in alerts} == {200, 450}


def test_customer_features(client: TestClient, tenants: dict[str, SeededTenant]) -> None:
    h = {"X-API-Key": tenants["helio"].keys["analyst"]}
    rows = client.get("/v1/features/customers", params={"as_of": "2025-01-01"}, headers=h).json()
    assert len(rows) == 40
    for r in rows:
        assert r["recency_days"] >= 0 and r["frequency"] >= 0
        if r["frequency"]:
            assert r["avg_order_value"] == pytest.approx(r["monetary"] / r["frequency"], abs=0.02)
    with client.app.state.session_factory() as s:  # type: ignore[attr-defined]
        n = s.scalar(
            select(func.count()).where(
                Order.tenant_id == tenants["helio"].tenant_id,
                Order.order_date < date(2025, 1, 1),
            )
        )
    # Point-in-time: only orders before as_of are counted.
    assert sum(r["frequency"] for r in rows) == n
