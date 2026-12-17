import pytest
from fastapi.testclient import TestClient

from cognivex_api.modules.warehouse.seed import SeededTenant

BASE = "/v1/text"


@pytest.fixture(scope="module")
def trained(client: TestClient, tenants: dict[str, SeededTenant]) -> dict[str, object]:
    r = client.post(f"{BASE}/tickets/train", headers={"X-API-Key": tenants["helio"].keys["admin"]})
    assert r.status_code == 201, r.text
    meta: dict[str, object] = r.json()["meta"]
    return meta


def test_router_quality(trained: dict[str, object]) -> None:
    f1 = trained["router_macro_f1"]
    assert isinstance(f1, dict)
    assert f1["tfidf_logreg"] > 0.85  # 5% label noise caps this near 0.95
    assert f1["scratch_tfidf_nb"] > 0.75
    sent = trained["sentiment_macro_f1"]
    assert isinstance(sent, dict) and sent["tfidf_logreg"] > sent["lexicon"] - 0.05


def test_analyse_routes_entities_and_masks(
    client: TestClient, tenants: dict[str, SeededTenant], trained: dict[str, object]
) -> None:
    h = {"X-API-Key": tenants["helio"].keys["viewer"]}
    body = {
        "subject": "Broken part",
        "body": "Gearbox HEL-0003 in EXT-5521 arrived cracked and leaking. Call 020 7946 0958 "
        "or mail ops@helio.example. Very disappointed.",
    }
    out = client.post(f"{BASE}/tickets/analyse", json=body, headers=h).json()
    assert out["category"] == "product_defect"
    assert out["sentiment"] == "negative"
    labels = {(e["label"], e["text"]) for e in out["entities"]}
    assert {("SKU", "HEL-0003"), ("ORDER_REF", "EXT-5521")} <= labels
    assert "[EMAIL]" in out["masked_body"] and "[PHONE]" in out["masked_body"]


def test_create_ticket_auto_routes(
    client: TestClient, tenants: dict[str, SeededTenant], trained: dict[str, object]
) -> None:
    h = {"X-API-Key": tenants["helio"].keys["viewer"]}
    r = client.post(
        f"{BASE}/tickets",
        json={"subject": "Double charge", "body": "We were charged twice for EXT-100, refund pls"},
        headers=h,
    )
    assert r.status_code == 201
    assert r.json()["routed_to"] == "billing"


def test_untrained_tenant_gets_404_and_unrouted_ticket(
    client: TestClient, tenants: dict[str, SeededTenant]
) -> None:
    h = {"X-API-Key": tenants["orbit"].keys["viewer"]}
    t = {"subject": "x", "body": "y"}
    assert client.post(f"{BASE}/tickets/analyse", json=t, headers=h).status_code == 404
    assert client.post(f"{BASE}/tickets", json=t, headers=h).json()["routed_to"] is None


def test_topics(client: TestClient, tenants: dict[str, SeededTenant]) -> None:
    h = {"X-API-Key": tenants["helio"].keys["analyst"]}
    topics = client.get(f"{BASE}/topics", params={"k": 4}, headers=h).json()["topics"]
    flat = {w for t in topics for w in t}
    assert len(topics) == 4
    assert {"invoice", "delivery"} & flat
