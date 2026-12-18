"""Tests added by the full-project verification pass: code paths the suite never executed
(coverage report) and failure modes that matter more than the happy path.

Uses its own app and database so budgets and patched providers cannot leak into the shared
session used by the other test files.
"""

import asyncio
import os
import sys
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cognivex_api import cli
from cognivex_api.core.config import Settings, get_settings
from cognivex_api.core.db import Base
from cognivex_api.main import create_app
from cognivex_api.modules.genai.gateway import AllProvidersFailedError
from cognivex_api.modules.llm import service as llm
from cognivex_api.modules.mlops import loadtest
from cognivex_api.modules.warehouse.seed import SeededTenant, seed_demo


@pytest.fixture(scope="module")
def isolated(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[tuple[TestClient, dict[str, SeededTenant]]]:
    tmp = tmp_path_factory.mktemp("gaps")
    settings = Settings(
        env="test",
        rate_limit_per_minute=0,
        log_json=False,
        database_url=f"sqlite:///{tmp / 'gaps.db'}",
        model_dir=str(tmp / "models"),
        llm_daily_token_budget=600,  # small enough to exhaust within a few calls
    )
    app = create_app(settings)
    Base.metadata.create_all(app.state.engine)
    with app.state.session_factory() as session:
        tenants = {t.slug: t for t in seed_demo(session)}
        session.commit()
    with TestClient(app) as client:
        yield client, tenants


def _h(tenants: dict[str, SeededTenant], role: str, slug: str = "helio") -> dict[str, str]:
    return {"X-API-Key": tenants[slug].keys[role]}


# --- failure modes ---------------------------------------------------------------------------


def test_all_providers_down_is_a_clean_503(
    isolated: tuple[TestClient, dict[str, SeededTenant]], monkeypatch: pytest.MonkeyPatch
) -> None:
    client, tenants = isolated

    def down(*args: Any, **kwargs: Any) -> Any:
        raise AllProvidersFailedError([{"provider": "all", "error": "simulated outage"}])

    monkeypatch.setattr(client.app.state.gateway, "complete", down)  # type: ignore[attr-defined]
    # Budget is read per request; lift it so earlier spending in this module cannot turn the
    # outage into a 429 (test order is random-safe).
    monkeypatch.setattr(client.app.state.settings, "llm_daily_token_budget", 10**9)  # type: ignore[attr-defined]
    h = _h(tenants, "analyst")
    for path, body in [
        ("/v1/genai/summarise", {"text": "Pallet arrived damaged at dock 4."}),
        ("/v1/genai/ask", {"question": "What is the returns window?"}),
        ("/v1/rag/answer", {"question": "How long do I have to report damage?"}),
    ]:
        r = client.post(path, json=body, headers=h)
        assert r.status_code == 503, (path, r.text)  # degraded, not a 500 crash
        assert "simulated outage" in r.json()["detail"]


def test_token_budget_exhaustion_returns_429(
    isolated: tuple[TestClient, dict[str, SeededTenant]],
) -> None:
    client, tenants = isolated
    h = _h(tenants, "analyst", "orbit")  # separate tenant: budgets are per tenant
    helio_before = client.get("/v1/genai/usage", headers=_h(tenants, "admin")).json()
    codes = [
        client.post(
            "/v1/genai/summarise", json={"text": f"Ticket {i}: " + "late delivery " * 40}, headers=h
        ).status_code
        for i in range(12)
    ]
    assert codes[0] == 200
    assert 429 in codes  # the budget eventually stops spending
    assert codes[codes.index(429) :] == [429] * (len(codes) - codes.index(429))  # and stays shut
    # helio's budget is untouched by orbit's spending
    usage = client.get("/v1/genai/usage", headers=_h(tenants, "admin")).json()
    assert usage["tokens_last_24h"] == helio_before["tokens_last_24h"]


# --- endpoints and functions the suite never executed ----------------------------------------


def test_audit_log_endpoint_is_admin_only_and_tenant_scoped(
    isolated: tuple[TestClient, dict[str, SeededTenant]],
) -> None:
    client, tenants = isolated
    client.post("/v1/insights/churn/train", headers=_h(tenants, "admin"))  # writes an audit event
    assert client.get("/v1/security/audit", headers=_h(tenants, "analyst")).status_code == 403
    rows = client.get("/v1/security/audit", params={"limit": 5}, headers=_h(tenants, "admin"))
    assert rows.status_code == 200
    events = rows.json()
    assert 1 <= len(events) <= 5
    assert any(e["action"] == "insights.churn.train" for e in events)
    orbit = client.get("/v1/security/audit", headers=_h(tenants, "admin", "orbit")).json()
    assert all(e["action"] != "insights.churn.train" for e in orbit)  # no cross-tenant leak
    bad = client.get("/v1/security/audit", params={"limit": 0}, headers=_h(tenants, "admin"))
    assert bad.status_code == 422


def test_lora_finetune_improves_category_loss(
    isolated: tuple[TestClient, dict[str, SeededTenant]],
) -> None:
    client, tenants = isolated
    tenant_id = tenants["helio"].tenant_id
    with client.app.state.session_factory() as session:  # type: ignore[attr-defined]
        base, _ = llm.pretrain(session, tenant_id, steps=150)
        _, meta = llm.lora_finetune(session, tenant_id, base, "billing", steps=150)
        assert meta["val_loss_after"] < meta["val_loss_before"]
        assert meta["trainable_pct"] < 5  # LoRA trains a small fraction of the weights
        with pytest.raises(ValueError, match="at least 20"):
            llm.lora_finetune(session, tenant_id, base, "no-such-category")


def test_cli_init_seed_and_stream_demo(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("COGNIVEX_DATABASE_URL", f"sqlite:///{tmp_path / 'cli.db'}")
    get_settings.cache_clear()
    try:
        for argv in (["init-db"], ["seed"], ["stream-demo"]):
            monkeypatch.setattr(sys, "argv", ["cognivex", *argv])
            cli.main()
        out = capsys.readouterr().out
        assert "tables created" in out
        assert "helio: viewer=cvx_" in out and "only their hashes are saved" in out
        assert os.path.exists(tmp_path / "cli.db")
        monkeypatch.setattr(sys, "argv", ["cognivex", "no-such-command"])
        with pytest.raises(SystemExit):
            cli.main()
    finally:
        get_settings.cache_clear()


def test_loadtest_counts_requests_and_errors() -> None:
    app = FastAPI()

    @app.get("/ok")
    def ok() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/boom")
    def boom() -> None:
        raise RuntimeError("server bug")

    async def go() -> tuple[dict[str, Any], dict[str, Any]]:
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            good = await loadtest.run(c, "/ok", users=4, seconds=0.3)
            bad = await loadtest.run(c, "/boom", users=2, seconds=0.2)
        return good, bad

    good, bad = asyncio.run(go())
    assert good["requests"] > 10 and good["error_rate"] == 0 and good["users"] == 4
    assert good["p95_ms"] >= good["p50_ms"] > 0
    assert bad["error_rate"] == 1.0  # every 500 is counted as an error


def test_concurrent_audit_writes_keep_one_valid_chain(
    isolated: tuple[TestClient, dict[str, SeededTenant]],
) -> None:
    """Found by API fuzzing: two simultaneous audited requests read the same chain head and
    the second insert violated UNIQUE(tenant_id, prev_hash), so a user got a 500."""
    from concurrent.futures import ThreadPoolExecutor

    from cognivex_api.core.security import Principal, Role
    from cognivex_api.modules.audit.service import record, verify_chain

    client, tenants = isolated
    factory = client.app.state.session_factory  # type: ignore[attr-defined]
    tenant = tenants["helio"]
    principal = Principal(tenant_id=tenant.tenant_id, key_id=1, role=Role.ADMIN)

    def write(i: int) -> None:
        with factory() as session:
            record(session, principal, "test.concurrent", f"item:{i}")

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(write, range(80)))  # raises if any write failed

    with factory() as session:
        result = verify_chain(session, tenant.tenant_id)
    assert result["valid"], result


# --- regressions for crashes found by API fuzzing (schemathesis) ------------------------------


def test_out_of_range_ids_are_422_not_500(
    isolated: tuple[TestClient, dict[str, SeededTenant]],
) -> None:
    client, tenants = isolated
    h = _h(tenants, "admin")
    huge = 2**63
    for method, path, body in [
        ("GET", f"/v1/agents/runs/{huge}", None),
        ("POST", f"/v1/agents/runs/{huge}/approval", {"approved": False}),
        ("GET", f"/v1/ingestion/runs/{huge}", None),
        ("GET", f"/v1/insights/recommendations/{huge}", None),
        ("GET", "/v1/agents/runs/0", None),
        ("GET", "/v1/agents/runs/2147483648", None),  # 2**31: overflows Postgres INTEGER
    ]:
        r = client.request(method, path, json=body, headers=h)
        assert r.status_code == 422, (path, r.status_code)
    assert client.get("/v1/agents/runs/2147483647", headers=h).status_code == 404  # max is fine


def test_generation_rejects_degenerate_temperature_and_seed(
    isolated: tuple[TestClient, dict[str, SeededTenant]],
) -> None:
    client, tenants = isolated
    h = _h(tenants, "analyst")
    for body in (
        {"prompt": "x", "temperature": 5e-324},
        {"prompt": "x", "temperature": 0.01},
        {"prompt": "x", "seed": 2**32},
        {"prompt": "x", "seed": -1},
    ):
        assert client.post("/v1/llm/generate", json=body, headers=h).status_code == 422, body


def test_segments_before_any_orders_is_a_clear_422(
    isolated: tuple[TestClient, dict[str, SeededTenant]],
) -> None:
    client, tenants = isolated
    h = _h(tenants, "analyst")
    early = client.get("/v1/insights/segments", params={"as_of": "2000-01-01"}, headers=h)
    assert early.status_code == 422 and "have orders by 2000-01-01" in early.json()["detail"]
    normal = client.get("/v1/insights/segments", params={"as_of": "2025-12-01"}, headers=h)
    assert normal.status_code == 200


def test_oversized_extraction_input_is_truncated_not_dropped(
    isolated: tuple[TestClient, dict[str, SeededTenant]],
) -> None:
    """20k characters used to exceed the context budget; the gateway then dropped the user's
    message and sent the model a prompt with no ticket at all."""
    client, tenants = isolated
    h = _h(tenants, "analyst")
    text = "Invoice INV-2207 charged twice, please refund. " + "0" * 19_900  # under the 20k cap
    r = client.post("/v1/genai/extract-ticket", json={"text": text}, headers=h)
    assert r.status_code == 200, r.text


def test_context_overflow_is_refused_never_silently_dropped() -> None:
    from cognivex_api.modules.genai.tokens import ContextOverflowError, fit_messages
    from cognivex_api.modules.genai.types import Message

    system = Message("system", "Be helpful.")
    history = [Message("user", "old question " * 50), Message("user", "new question")]
    fitted, dropped = fit_messages([system, *history], budget=50)
    assert dropped == 1 and fitted[-1].content == "new question"  # old history trimmed: fine
    with pytest.raises(ContextOverflowError):
        fit_messages([system, Message("user", "word " * 5000)], budget=50)


def test_empty_or_garbage_csv_upload_is_422(
    isolated: tuple[TestClient, dict[str, SeededTenant]],
) -> None:
    client, tenants = isolated
    h = _h(tenants, "analyst")
    for name, payload in [
        ("empty.csv", b""),
        ("blank.csv", b"\r\n"),
        ("binary.csv", bytes(range(256))),
    ]:
        r = client.post(
            "/v1/ingestion/orders", files={"file": (name, payload, "text/csv")}, headers=h
        )
        assert r.status_code == 422, (name, r.status_code, r.text[:200])


def test_onednn_workaround_applies_only_to_linux_arm64() -> None:
    from cognivex_api.core.torch_runtime import needs_onednn_workaround

    assert needs_onednn_workaround("Linux", "aarch64")
    assert needs_onednn_workaround("Linux", "arm64")
    assert not needs_onednn_workaround("Linux", "x86_64")  # keep oneDNN speed on x86 servers
    assert not needs_onednn_workaround("Darwin", "arm64")  # macOS uses a different backend
