from fastapi.testclient import TestClient

from cognivex_api.modules.warehouse.seed import SeededTenant


def test_reports(client: TestClient, tenants: dict[str, SeededTenant]) -> None:
    for slug in ("helio", "orbit"):
        headers = {"X-API-Key": tenants[slug].keys["analyst"]}
        overview = client.get("/v1/reporting/overview", headers=headers).json()
        assert overview["customers"] > 0 and overview["products"] > 0
        months = client.get("/v1/insights/revenue-trend", headers=headers).json()["months"]
        current = months[-1]
        url = "/v1/reporting/monthly"
        report = client.get(url, params={"month": current["month"]}, headers=headers).json()
        assert sum(d["orders"] for d in report["days"]) == current["orders"]
        assert round(sum(float(d["revenue"]) for d in report["days"]), 2) == current["revenue"]
        assert 1 <= len(report["products"]) <= 5
        assert client.get(url, params={"month": "2025-13"}, headers=headers).status_code == 422
        viewer = {"X-API-Key": tenants[slug].keys["viewer"]}
        assert (
            client.get(url, params={"month": current["month"]}, headers=viewer).status_code == 403
        )
        assert client.get("/v1/reporting/overview", headers=viewer).status_code == 403
