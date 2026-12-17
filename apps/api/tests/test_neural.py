from fastapi.testclient import TestClient

from cognivex_api.modules.warehouse.seed import SeededTenant


def test_autoencoder_flags_fat_finger_orders(
    client: TestClient, tenants: dict[str, SeededTenant]
) -> None:
    h = {"X-API-Key": tenants["helio"].keys["analyst"]}
    body = client.get("/v1/neural/anomalous-orders", headers=h).json()
    refs = [a["external_ref"] or "" for a in body["anomalies"]]
    caught = sum(r.startswith("FATFINGER") for r in refs)
    assert caught >= 4, refs  # at least 4 of the 5 injected orders in the flagged set
    assert body["anomalies"][0]["max_quantity"] >= 400


def test_demand_lstm_train_and_forecast(
    client: TestClient, tenants: dict[str, SeededTenant]
) -> None:
    admin = {"X-API-Key": tenants["helio"].keys["admin"]}
    r = client.post("/v1/neural/demand/train", headers=admin)
    assert r.status_code == 201, r.text
    meta = r.json()["meta"]
    assert meta["test_days"] > 100
    assert meta["test_mae"]["lstm"] > 0
    analyst = {"X-API-Key": tenants["helio"].keys["analyst"]}
    fc = client.get("/v1/neural/demand/forecast", headers=analyst).json()
    assert len(fc["forecast"]) == 7
    assert all(d["orders"] >= 0 for d in fc["forecast"])
    assert fc["beats_baseline"] == meta["beats_baseline"]
