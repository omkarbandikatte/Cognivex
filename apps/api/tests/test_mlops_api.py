from datetime import date
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier
from sqlalchemy.exc import IntegrityError

from cognivex_api.core.model_store import ModelStore
from cognivex_api.modules.features.service import FEATURE_COLUMNS
from cognivex_api.modules.insights import churn
from cognivex_api.modules.mlops import churn_ops
from cognivex_api.modules.mlops.models import ModelVersion
from cognivex_api.modules.warehouse.seed import SeededTenant

R = "/v1/mlops/registry"


def _h(t: dict[str, SeededTenant], role: str, slug: str = "helio") -> dict[str, str]:
    return {"X-API-Key": t[slug].keys[role]}


def _train_churn(client: TestClient, t: dict[str, SeededTenant]) -> str:
    r = client.post("/v1/insights/churn/train", headers=_h(t, "admin"))
    assert r.status_code == 201, r.text
    version: str = r.json()["version"]
    return version


@pytest.fixture(scope="module")
def versions(client: TestClient, tenants: dict[str, SeededTenant]) -> dict[str, str]:
    v1, v2 = _train_churn(client, tenants), _train_churn(client, tenants)
    state: Any = client.app.state  # type: ignore[attr-defined]
    tid = tenants["helio"].tenant_id
    weak = churn._pipeline(DummyClassifier(strategy="prior"))  # constant scores: AUC 0.5
    with state.session_factory() as s:
        dates = churn._snapshot_dates(s, tid)[:3]
        data = churn.build_snapshots(s, tid, dates)
    weak.fit(data[FEATURE_COLUMNS + churn.CATEGORICAL], data["churned"])
    store = state.model_store
    # Record the window it was fit on, as real training does: with no promoted version, drift
    # falls back to the latest artifact, and in random test order that can be this one.
    meta = {
        "algorithm": "dummy_prior",
        "metrics": {"roc_auc": 0.5},
        "train_window": [str(dates[0]), str(dates[-1])],
    }
    v3 = store.save(tenants["helio"].tenant_id, "churn", weak, meta)
    return {"v1": v1, "v2": v2, "weak": v3}


def test_registry_gate_and_rollback(
    client: TestClient, tenants: dict[str, SeededTenant], versions: dict[str, str]
) -> None:
    admin, analyst = _h(tenants, "admin"), _h(tenants, "analyst")
    for v in versions.values():
        assert client.post(f"{R}/churn/{v}", headers=admin).status_code == 201
    assert client.post(f"{R}/churn/{versions['v1']}", headers=admin).status_code == 409  # once only
    assert client.post(f"{R}/churn/19990101T000000000000", headers=admin).status_code == 404
    assert client.post(f"{R}/churn/..%2F..%2Fetc", headers=admin).status_code == 404  # no traversal
    assert (
        client.post(f"{R}/churn/{versions['v1']}/promote", json={}, headers=analyst).status_code
        == 403
    )

    first = client.post(f"{R}/churn/{versions['v1']}/promote", json={}, headers=admin).json()
    assert first["stage"] == "production" and first["evidence"]["champion"] is None
    lineage = first["lineage"]
    assert {"train_window", "features", "sha256", "algorithm"} <= set(lineage)

    second = client.post(f"{R}/churn/{versions['v2']}/promote", json={}, headers=admin).json()
    ev = second["evidence"]
    assert second["stage"] == "production" and ev["champion"] == versions["v1"]
    assert ev["auc_diff_ci95"][0] >= -0.01 and "mcnemar" in ev

    blocked = client.post(f"{R}/churn/{versions['weak']}/promote", json={}, headers=admin)
    assert blocked.status_code == 409
    detail = blocked.json()["detail"]["evidence"]
    assert (
        detail["passed"] is False
        and detail["challenger_auc"] < 0.6
        and detail["auc_diff_ci95"][1] < 0
    )

    stages = {
        m["version"]: m["stage"]
        for m in client.get(R, params={"name": "churn"}, headers=analyst).json()
    }
    assert stages == {
        versions["v1"]: "archived",
        versions["v2"]: "production",
        versions["weak"]: "candidate",
    }
    assert (
        client.post(
            f"{R}/churn/{versions['v2']}/promote", json={"stage": "staging"}, headers=admin
        ).status_code
        == 409
    )

    back = client.post(f"{R}/churn/rollback", headers=admin).json()
    assert back["version"] == versions["v1"] and back["stage"] == "production"
    scores = client.get("/v1/insights/churn/scores", headers=analyst)
    assert (
        scores.json()["model_version"] == versions["v1"]
    )  # serving follows the registry, not "latest"
    timing = scores.headers["server-timing"]
    assert "model_load.churn" in timing and "churn.score" in timing and "total;dur=" in timing
    assert client.get(R, headers=_h(tenants, "analyst", "orbit")).json() == []  # tenant-scoped


def test_database_allows_one_production_version(
    client: TestClient, tenants: dict[str, SeededTenant]
) -> None:
    with client.app.state.session_factory() as s:  # type: ignore[attr-defined]
        for v in ("x1", "x2"):
            s.add(
                ModelVersion(
                    tenant_id=tenants["orbit"].tenant_id,
                    name="demo",
                    version=v,
                    stage="production",
                    metrics={},
                    lineage={},
                    registered_by=1,
                )
            )
        with pytest.raises(IntegrityError):
            s.flush()


def test_churn_drift(
    client: TestClient, tenants: dict[str, SeededTenant], versions: dict[str, str]
) -> None:
    h = _h(tenants, "analyst")
    ref = client.get("/v1/mlops/churn/drift", headers=h).json()["reference_date"]
    same = client.get("/v1/mlops/churn/drift", params={"as_of": ref}, headers=h).json()
    assert (
        same["drifted_features"] == []
        and same["prediction_psi"] < 0.01
        and same["recommendation"] == "ok"
    )
    later: dict[str, Any] = client.get(
        "/v1/mlops/churn/drift", params={"as_of": "2027-06-30"}, headers=h
    ).json()
    assert later["features"]["recency_days"]["status"] == "drift"  # nobody has ordered for months
    assert later["recommendation"] == "retrain"
    assert (
        client.get("/v1/mlops/churn/drift", headers=_h(tenants, "analyst", "orbit")).status_code
        == 404
    )


def test_metrics_endpoint(
    client: TestClient, tenants: dict[str, SeededTenant], versions: dict[str, str]
) -> None:
    client.get("/health")
    client.get("/v1/insights/churn/scores", headers=_h(tenants, "analyst"))
    # Hit the promote route itself (403 for an analyst is enough), so the template assertion
    # below does not depend on the registry test having run first.
    client.post(f"{R}/churn/{versions['v1']}/promote", json={}, headers=_h(tenants, "analyst"))
    text = client.get("/metrics", headers=_h(tenants, "admin")).text
    assert 'cognivex_http_requests_total{route="/health",method="GET",status="200"}' in text
    assert 'route="/v1/mlops/registry/{name}/{version}/promote"' in text  # templates, not raw ids
    assert 'le="+Inf"' in text and 'cognivex_model_predictions_total{model="churn"' in text
    assert client.get("/metrics", headers=_h(tenants, "viewer")).status_code == 403


def test_onnx_export(client: TestClient, tenants: dict[str, SeededTenant]) -> None:
    # orbit stays untrained: other suites rely on it having no vision model (shared session)
    assert (
        client.post("/v1/mlops/vision/export", headers=_h(tenants, "admin", "orbit")).status_code
        == 404
    )
    admin = _h(tenants, "admin")
    r = client.post(
        "/v1/vision/train", json={"n_train": 200, "epochs": 2, "source_epochs": 1}, headers=admin
    )
    assert r.status_code == 201, r.text
    out = client.post("/v1/mlops/vision/export", headers=admin).json()["benchmark"]
    for b in ("batch_1", "batch_32"):
        assert out[b]["max_abs_diff"] < 1e-4 and out[b]["same_argmax"]
        assert out[b]["onnxruntime"]["p50_ms"] > 0


def test_drift_without_training_window_is_a_clear_error(
    client: TestClient, tenants: dict[str, SeededTenant], tmp_path: Path
) -> None:
    # A private store: saving into the shared one would change what other tests serve.
    store = ModelStore(tmp_path)
    tid = tenants["helio"].tenant_id
    store.save(tid, "churn", DummyClassifier(), {"metrics": {}})  # no train_window recorded
    state: Any = client.app.state  # type: ignore[attr-defined]
    with state.session_factory() as s, pytest.raises(churn_ops.MissingTrainingWindowError):
        churn_ops.drift_report(store, s, tid, None, date(2025, 12, 1))
    # the endpoint maps this error to 409 (see mlops/api.py), never a 500
    assert issubclass(churn_ops.MissingTrainingWindowError, ValueError)
