from typing import Any

import pytest
import torch
from fastapi.testclient import TestClient

from cognivex_api.modules.llm.gpt import GPT, GPTConfig, LoRALinear, apply_lora, count_params
from cognivex_api.modules.warehouse.seed import SeededTenant


def test_lora_starts_at_base_and_merges_exactly() -> None:
    torch.manual_seed(0)
    base = torch.nn.Linear(16, 8)
    lora = LoRALinear(base, r=2)
    x = torch.randn(4, 16)
    torch.testing.assert_close(lora(x), base(x))  # B = 0 at init
    with torch.no_grad():
        lora.B.normal_()
    torch.testing.assert_close(lora.merged()(x), lora(x))
    assert not base.weight.requires_grad


def test_apply_lora_freezes_base() -> None:
    model = apply_lora(GPT(GPTConfig(vocab_size=50, n_layer=1, d_model=32)), r=2)
    total, trainable = count_params(model)
    assert 0 < trainable < 0.1 * total


def test_causal_model_ignores_future_tokens() -> None:
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=30, n_layer=1, d_model=32, dropout=0.0)).eval()
    a = torch.tensor([[1, 2, 3, 4]])
    b = torch.tensor([[1, 2, 3, 9]])  # differs only at the last position
    la, _ = model(a)
    lb, _ = model(b)
    torch.testing.assert_close(la[:, :3], lb[:, :3])


@pytest.fixture(scope="module")
def pretrained(client: TestClient, tenants: dict[str, SeededTenant]) -> dict[str, Any]:
    h = {"X-API-Key": tenants["helio"].keys["admin"]}
    r = client.post("/v1/llm/pretrain", json={"steps": 150}, headers=h)
    assert r.status_code == 201, r.text
    meta: dict[str, Any] = r.json()["meta"]
    return meta


def test_pretrain_beats_unigram(pretrained: dict[str, Any]) -> None:
    assert pretrained["beats_unigram"]
    assert pretrained["val_loss"] < pretrained["first_train_loss"]
    assert pretrained["chars_per_token"] > 1.2  # BPE compresses


def test_generate_is_seeded_and_role_gated(
    client: TestClient, tenants: dict[str, SeededTenant], pretrained: dict[str, Any]
) -> None:
    body = {"prompt": "The courier says", "max_new_tokens": 15, "seed": 3}
    h = {"X-API-Key": tenants["helio"].keys["analyst"]}
    a = client.post("/v1/llm/generate", json=body, headers=h).json()
    b = client.post("/v1/llm/generate", json=body, headers=h).json()
    assert a["completion"] == b["completion"] and a["model_version"]
    viewer = {"X-API-Key": tenants["helio"].keys["viewer"]}
    assert client.post("/v1/llm/generate", json=body, headers=viewer).status_code == 403
    orbit = {"X-API-Key": tenants["orbit"].keys["analyst"]}
    assert client.post("/v1/llm/generate", json=body, headers=orbit).status_code == 404
