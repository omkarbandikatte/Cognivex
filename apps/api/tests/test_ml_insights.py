from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cognivex_api.core.model_store import ModelIntegrityError, ModelStore
from cognivex_api.modules.warehouse.seed import SeededTenant

BASE = "/v1/insights"


@pytest.fixture(scope="module")
def trained(client: TestClient, tenants: dict[str, SeededTenant]) -> dict[str, object]:
    r = client.post(f"{BASE}/churn/train", headers={"X-API-Key": tenants["helio"].keys["admin"]})
    assert r.status_code == 201, r.text
    body: dict[str, object] = r.json()
    return body


def test_churn_requires_admin_to_train(
    client: TestClient, tenants: dict[str, SeededTenant]
) -> None:
    h = {"X-API-Key": tenants["helio"].keys["analyst"]}
    assert client.post(f"{BASE}/churn/train", headers=h).status_code == 403


def test_scores_404_before_training(client: TestClient, tenants: dict[str, SeededTenant]) -> None:
    h = {"X-API-Key": tenants["orbit"].keys["analyst"]}
    assert client.get(f"{BASE}/churn/scores", headers=h).status_code == 404


def test_churn_model_learns_signal(trained: dict[str, object]) -> None:
    meta = trained["meta"]
    assert isinstance(meta, dict)
    # Time-based holdout: must clearly beat random guessing (0.5).
    assert meta["metrics"]["roc_auc"] > 0.75
    assert meta["metrics"]["pr_auc"] > meta["base_rate_test"]
    assert meta["train_window"][1] == meta["test_window"][0]
    top_feature = next(iter(meta["permutation_importance"]))
    assert top_feature in {"recency_days", "orders_last_90d", "frequency"}


def test_churn_scores_rank_inactive_customers_first(
    client: TestClient, tenants: dict[str, SeededTenant], trained: dict[str, object]
) -> None:
    h = {"X-API-Key": tenants["helio"].keys["analyst"]}
    body = client.get(
        f"{BASE}/churn/scores", params={"as_of": "2025-10-01", "top": 40}, headers=h
    ).json()
    # The registry decides what serves (Phase 13): a version promoted to production by another
    # test keeps serving even after newer training. Only with no production version does the
    # latest trained model serve. (Found by running the suite in random order.)
    registry = client.get(
        "/v1/mlops/registry",
        params={"name": "churn"},
        headers={"X-API-Key": tenants["helio"].keys["analyst"]},
    ).json()
    production = [v["version"] for v in registry if v["stage"] == "production"]
    assert body["model_version"] == (production[0] if production else trained["version"])
    probs = [c["churn_probability"] for c in body["customers"]]
    assert probs == sorted(probs, reverse=True)
    top, bottom = body["customers"][:5], body["customers"][-5:]
    assert min(c["recency_days"] for c in top) > max(c["recency_days"] for c in bottom)


def test_segments(client: TestClient, tenants: dict[str, SeededTenant]) -> None:
    h = {"X-API-Key": tenants["helio"].keys["analyst"]}
    body = client.get(f"{BASE}/segments", params={"as_of": "2025-12-01"}, headers=h).json()
    assert sum(s["customers"] for s in body["segments"]) == 40
    assert body["segments"][0]["segment"] == "champions"
    assert body["segments"][0]["monetary"] >= body["segments"][-1]["monetary"]
    assert -1 <= body["silhouette"] <= 1


def test_anomalies_find_incident_days(client: TestClient, tenants: dict[str, SeededTenant]) -> None:
    h = {"X-API-Key": tenants["helio"].keys["analyst"]}
    days = {
        a["day"]
        for a in client.get(f"{BASE}/anomalies/daily-revenue", headers=h).json()["anomalies"]
    }
    assert {"2024-05-14", "2025-03-09"} <= days
    assert len(days) <= 10  # fat-finger order days are legitimately anomalous too


def test_forecast_beats_or_matches_baseline(
    client: TestClient, tenants: dict[str, SeededTenant]
) -> None:
    h = {"X-API-Key": tenants["helio"].keys["analyst"]}
    body = client.get(f"{BASE}/forecast", params={"horizon": 3}, headers=h).json()
    assert len(body["forecast"]) == 3
    assert body["forecast"][0]["month"] == "2026-01"
    assert body["backtest_mae"][body["method"]] == min(body["backtest_mae"].values())


def test_recommendations(client: TestClient, tenants: dict[str, SeededTenant]) -> None:
    h = {"X-API-Key": tenants["helio"].keys["analyst"]}
    items = client.get(f"{BASE}/recommendations/1", headers=h).json()["items"]
    assert 0 < len(items) <= 5
    scores = [i["score"] for i in items]
    assert scores == sorted(scores, reverse=True)
    # Another tenant's customer id yields nothing (tenant isolation).
    other = {"X-API-Key": tenants["orbit"].keys["analyst"]}
    assert client.get(f"{BASE}/recommendations/1", headers=other).json()["items"] == []


def test_model_store_detects_tampering(tmp_path: Path) -> None:
    store = ModelStore(tmp_path)
    version = store.save(1, "demo", {"w": [1, 2]}, {"note": "x"})
    assert store.load(1, "demo").model == {"w": [1, 2]}
    (tmp_path / "1" / "demo" / version / "model.joblib").write_bytes(b"evil")
    # The already-verified copy stays cached in this process (documented trade-off); any load
    # from disk, e.g. after a restart or cache eviction, verifies the checksum and refuses.
    assert store.load(1, "demo").model == {"w": [1, 2]}
    with pytest.raises(ModelIntegrityError):
        ModelStore(tmp_path).load(1, "demo")
    with pytest.raises(ValueError):
        store.save(1, "../escape", {}, {})


def test_model_store_cache(tmp_path: Path) -> None:
    store = ModelStore(tmp_path, cache_size=2)
    v1 = store.save(1, "demo", {"v": 1}, {})
    v2 = store.save(1, "demo", {"v": 2}, {})
    a = store.load(1, "demo", v1)
    assert store.load(1, "demo", v1) is a  # cache hit: the same object, no unpickling
    store.load(1, "demo", v2)
    v3 = store.save(1, "demo", {"v": 3}, {})
    store.load(1, "demo", v3)  # evicts v1 (least recently used)
    assert store.load(1, "demo", v1) is not a
    assert store.load(1, "demo").model == {"v": 3}  # "latest" still resolves on disk
    with pytest.raises(LookupError):
        store.load(1, "demo", "../../etc")
