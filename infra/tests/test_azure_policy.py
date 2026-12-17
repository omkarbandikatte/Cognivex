"""Policy-as-code for the Azure templates: compile the Bicep to ARM JSON and assert the
security and cost guarantees on every resource. A template change that, say, re-enables
PostgreSQL passwords or removes the budget fails CI before anyone can deploy it.

Compiling is local (no Azure calls). Skipped if neither `bicep` nor `az` is installed.
"""

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

MAIN = Path(__file__).resolve().parents[1] / "azure" / "main.bicep"
TAGGED_TYPES = {
    "Microsoft.OperationalInsights/workspaces",
    "Microsoft.Insights/components",
    "Microsoft.ManagedIdentity/userAssignedIdentities",
    "Microsoft.KeyVault/vaults",
    "Microsoft.Storage/storageAccounts",
    "Microsoft.DBforPostgreSQL/flexibleServers",
    "Microsoft.App/managedEnvironments",
    "Microsoft.App/containerApps",
}
KEY_VAULT_SECRETS_USER = "4633458b-17de-408a-b874-0445c86b69e6"  # built-in role: read secrets only
FORBIDDEN_TYPES = {  # cost or attack-surface decisions made in Phase 15; change them deliberately
    "Microsoft.ContainerRegistry/registries",  # GHCR is free
    "Microsoft.Network/privateEndpoints",
    "Microsoft.Network/applicationGateways",
    "Microsoft.MachineLearningServices/workspaces",
}


def _compile() -> dict[str, Any]:
    # Full paths from shutil.which: on Windows the CLI is `az.cmd`, which subprocess cannot
    # launch by its bare name.
    bicep = shutil.which("bicep") or next(
        (str(p) for p in (Path.home() / ".azure/bin").glob("bicep*") if p.is_file()), None
    )
    az = shutil.which("az")
    if bicep:
        cmd = [bicep, "build", str(MAIN), "--stdout"]
    elif az:
        cmd = [az, "bicep", "build", "--file", str(MAIN), "--stdout"]
    else:
        pytest.skip("bicep / az CLI not installed")
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=True)  # noqa: S603
    compiled: dict[str, Any] = json.loads(out.stdout)
    return compiled


def _resources(template: dict[str, Any]) -> list[dict[str, Any]]:
    """All resources, descending into module deployments (nested templates)."""
    found = []
    res = template.get("resources", [])
    for r in res.values() if isinstance(res, dict) else res:
        found.append(r)
        if r.get("type") == "Microsoft.Resources/deployments":
            found += _resources(r["properties"]["template"])
    return found


@pytest.fixture(scope="module")
def template() -> dict[str, Any]:
    return _compile()


@pytest.fixture(scope="module")
def resources(template: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    by_type: dict[str, list[dict[str, Any]]] = {}
    for r in _resources(template):
        by_type.setdefault(r["type"], []).append(r)
    return by_type


def _one(resources: dict[str, list[dict[str, Any]]], kind: str) -> dict[str, Any]:
    assert len(resources[kind]) == 1, kind
    return resources[kind][0]


def test_every_taggable_resource_is_tagged(resources: dict[str, list[dict[str, Any]]]) -> None:
    for kind in TAGGED_TYPES:
        for r in resources[kind]:
            assert "tags" in r, f"{kind} has no tags (needed for cost tracking and ttl teardown)"


def test_no_expensive_or_unplanned_services(resources: dict[str, list[dict[str, Any]]]) -> None:
    assert not FORBIDDEN_TYPES & set(resources)
    pg = _one(resources, "Microsoft.DBforPostgreSQL/flexibleServers")
    assert pg["sku"]["tier"] == "Burstable"
    assert pg["properties"]["highAvailability"]["mode"] == "Disabled"
    assert pg["properties"]["backup"]["geoRedundantBackup"] == "Disabled"


def test_cost_guards(template: dict[str, Any], resources: dict[str, list[dict[str, Any]]]) -> None:
    budget = _one(resources, "Microsoft.Consumption/budgets")["properties"]
    kinds = {(n["thresholdType"], n["threshold"]) for n in budget["notifications"].values()}
    assert {("Actual", 80), ("Actual", 100), ("Forecasted", 100)} <= kinds
    logs = _one(resources, "Microsoft.OperationalInsights/workspaces")["properties"]
    quota = logs["workspaceCapping"]["dailyQuotaGb"]  # "[json(parameters('dailyQuotaGb'))]"
    assert "dailyQuotaGb" in quota
    monitoring = next(r for r in _resources(template) if r.get("name") == "monitoring")
    cap = float(monitoring["properties"]["template"]["parameters"]["dailyQuotaGb"]["defaultValue"])
    assert cap <= 0.1  # ingestion is $2.30/GB: a larger cap can exceed the whole budget
    app = _one(resources, "Microsoft.App/containerApps")["properties"]["template"]
    assert app["scale"]["minReplicas"] == 0 and app["scale"]["maxReplicas"] <= 3


def test_identity_and_secrets(
    template: dict[str, Any], resources: dict[str, list[dict[str, Any]]]
) -> None:
    pg = _one(resources, "Microsoft.DBforPostgreSQL/flexibleServers")["properties"]["authConfig"]
    assert pg["passwordAuth"] == "Disabled" and pg["activeDirectoryAuth"] == "Enabled"
    kv = _one(resources, "Microsoft.KeyVault/vaults")["properties"]
    assert kv["enableRbacAuthorization"] is True and kv["enableSoftDelete"] is True
    app = _one(resources, "Microsoft.App/containerApps")
    assert app["identity"]["type"] == "UserAssigned"
    secrets = {s["name"]: s for s in app["properties"]["configuration"]["secrets"]}
    assert "keyVaultUrl" in secrets["secret-key"] and "value" not in secrets["secret-key"]
    env = {e["name"]: e for e in app["properties"]["template"]["containers"][0]["env"]}
    assert env["COGNIVEX_SECRET_KEY"] == {"name": "COGNIVEX_SECRET_KEY", "secretRef": "secret-key"}
    assert (
        env["COGNIVEX_ENV"]["value"] == "prod" and env["COGNIVEX_DB_ENTRA_AUTH"]["value"] == "true"
    )
    roles = resources["Microsoft.Authorization/roleAssignments"]
    assert len(roles) == 1  # exactly one grant, and it is read-only secrets access
    assert "variables('keyVaultSecretsUser')" in roles[0]["properties"]["roleDefinitionId"]
    kv_module = next(r for r in _resources(template) if r.get("name") == "keyvault")["properties"][
        "template"
    ]
    assert kv_module["variables"]["keyVaultSecretsUser"] == KEY_VAULT_SECRETS_USER


def test_network_and_transport(resources: dict[str, list[dict[str, Any]]]) -> None:
    st = _one(resources, "Microsoft.Storage/storageAccounts")["properties"]
    assert st["minimumTlsVersion"] == "TLS1_2" and st["supportsHttpsTrafficOnly"] is True
    assert st["allowBlobPublicAccess"] is False
    ingress = _one(resources, "Microsoft.App/containerApps")["properties"]["configuration"][
        "ingress"
    ]
    assert ingress["allowInsecure"] is False and ingress["targetPort"] == 8000
    probes = {
        p["type"]
        for p in _one(resources, "Microsoft.App/containerApps")["properties"]["template"][
            "containers"
        ][0]["probes"]
    }
    assert probes == {"Liveness", "Readiness", "Startup"}


def test_parameters_are_safe(template: dict[str, Any]) -> None:
    params = template["parameters"]
    assert (
        params["secretKey"]["type"] == "securestring" and "defaultValue" not in params["secretKey"]
    )
    assert (
        "defaultValue" not in params["image"]
    )  # images are pinned per deployment, never defaulted
    assert "defaultValue" not in params["alertEmail"] and "defaultValue" not in params["ttl"]
