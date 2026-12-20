from fastapi.testclient import TestClient

from cognivex_api.modules.warehouse.seed import SeededTenant


def _h(t: dict[str, SeededTenant], role: str, slug: str = "helio") -> dict[str, str]:
    return {"X-API-Key": t[slug].keys[role]}


def test_answer_with_citations_and_tenant_specific_facts(
    client: TestClient, tenants: dict[str, SeededTenant]
) -> None:
    q = {"question": "How many days do I have to return an unused part?"}
    helio = client.post("/v1/rag/answer", json=q, headers=_h(tenants, "viewer")).json()
    orbit = client.post("/v1/rag/answer", json=q, headers=_h(tenants, "viewer", "orbit")).json()
    assert helio["citations"][0]["title"] == "Returns policy" and not helio["abstained"]
    assert "30 days" in helio["citations"][0]["snippet"]
    assert "14 days" in orbit["citations"][0]["snippet"]  # each tenant sees only its own policy
    assert "[1]" in helio["answer"] and helio["invalid_citations"] == []


def test_permission_aware_retrieval(client: TestClient, tenants: dict[str, SeededTenant]) -> None:
    q = {"question": "What discount can an account manager approve?", "k": 10}
    viewer = client.post("/v1/rag/search", json=q, headers=_h(tenants, "viewer")).json()["hits"]
    admin = client.post("/v1/rag/search", json=q, headers=_h(tenants, "admin")).json()["hits"]
    assert "Internal pricing guidelines" not in {h["title"] for h in viewer}
    assert admin[0]["title"] == "Internal pricing guidelines"


def test_paraphrase_needs_dense_retrieval(
    client: TestClient, tenants: dict[str, SeededTenant]
) -> None:
    q = {"question": "How long is the motor guarantee?", "k": 3}
    bm25 = client.post(
        "/v1/rag/search", json={**q, "mode": "bm25"}, headers=_h(tenants, "viewer")
    ).json()
    hybrid = client.post(
        "/v1/rag/search", json={**q, "mode": "hybrid"}, headers=_h(tenants, "viewer")
    ).json()
    assert hybrid["hits"][0]["title"] == "Warranty"
    assert all(h["title"] != "Warranty" for h in bm25["hits"][:1])


def test_ingest_updates_index_and_abstains_when_unknown(
    client: TestClient, tenants: dict[str, SeededTenant]
) -> None:
    doc = {
        "title": "Forklift safety",
        "markdown": "# Forklift safety\n## Speed\nForklifts must not exceed 8 km/h in aisles.",
    }
    assert (
        client.post("/v1/rag/documents", json=doc, headers=_h(tenants, "viewer")).status_code == 403
    )
    r = client.post("/v1/rag/documents", json=doc, headers=_h(tenants, "admin"))
    assert r.status_code == 201
    hits = client.post(
        "/v1/rag/search",
        json={"question": "forklift speed limit in aisles"},
        headers=_h(tenants, "viewer"),
    ).json()["hits"]
    assert hits[0]["title"] == "Forklift safety"
    out = client.post(
        "/v1/rag/answer", json={"question": "zzqx vprt wlkj"}, headers=_h(tenants, "viewer")
    ).json()
    assert out["abstained"] and out["citations"] == []


def test_eval_reports_all_modes(client: TestClient, tenants: dict[str, SeededTenant]) -> None:
    ev = client.get("/v1/rag/eval", headers=_h(tenants, "admin", "orbit")).json()
    assert ev["hybrid"]["recall_at_k"] >= ev["bm25"]["recall_at_k"]
    assert ev["hybrid"]["recall_at_k"] >= 0.9
    assert client.get("/v1/rag/eval", headers=_h(tenants, "analyst")).status_code == 403


def test_library_access(client: TestClient, tenants: dict[str, SeededTenant]) -> None:
    path = "/v1/rag/library"
    doc = {"title": "Private handbook", "markdown": "Staff instructions", "min_role": "analyst"}
    created = client.post("/v1/rag/documents", json=doc, headers=_h(tenants, "admin"))
    assert created.status_code == 201
    ref = {"document_id": created.json()["id"]}
    for role, slug, visible in [
        ("admin", "helio", True),
        ("analyst", "helio", True),
        ("viewer", "helio", False),
        ("admin", "orbit", False),
    ]:
        headers = _h(tenants, role, slug)
        rows = client.get(path, params={"title": "private handbook"}, headers=headers).json()[
            "documents"
        ]
        assert bool(rows) == visible
        response = client.get(path, params=ref, headers=headers)
        assert response.status_code == (200 if visible else 404)
        if visible:
            assert response.json()["content"] == doc["markdown"]
    doc["markdown"] = "   "
    assert (
        client.post("/v1/rag/documents", json=doc, headers=_h(tenants, "admin")).status_code == 422
    )
