"""File-based model store: versioned artefacts + metadata per tenant.

Layout: <model_dir>/<tenant_id>/<name>/<version>/{model.joblib, meta.json}

Security: joblib/pickle files execute code when loaded, so a tampered file is remote code
execution. We only load from our own directory, and we verify a SHA-256 digest recorded at save
time before unpickling. Phase 13 replaces this with a registry (stages, lineage). Phase 14 adds
signing.
"""

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib

_NAME = re.compile(r"^[a-z0-9_-]{1,64}$")


class ModelNotFoundError(LookupError):
    pass


class ModelIntegrityError(RuntimeError):
    pass


@dataclass(frozen=True)
class StoredModel:
    model: Any
    meta: dict[str, Any]


class ModelStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _dir(self, tenant_id: int, name: str) -> Path:
        if not _NAME.match(name):  # blocks path traversal via the name
            raise ValueError(f"invalid model name {name!r}")
        return self.root / str(int(tenant_id)) / name

    def save(self, tenant_id: int, name: str, model: Any, meta: dict[str, Any]) -> str:
        version = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
        target = self._dir(tenant_id, name) / version
        target.mkdir(parents=True, exist_ok=False)
        path = target / "model.joblib"
        joblib.dump(model, path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        full_meta = {**meta, "version": version, "sha256": digest, "name": name}
        (target / "meta.json").write_text(json.dumps(full_meta, indent=2, default=str))
        return version

    def latest_version(self, tenant_id: int, name: str) -> str:
        base = self._dir(tenant_id, name)
        versions = sorted(p.name for p in base.glob("*") if (p / "meta.json").exists())
        if not versions:
            raise ModelNotFoundError(f"no trained '{name}' model for this tenant")
        return versions[-1]

    def load(self, tenant_id: int, name: str, version: str | None = None) -> StoredModel:
        version = version or self.latest_version(tenant_id, name)
        target = self._dir(tenant_id, name) / version
        meta = json.loads((target / "meta.json").read_text())
        path = target / "model.joblib"
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
            raise ModelIntegrityError(f"checksum mismatch for {name}:{version}")
        return StoredModel(model=joblib.load(path), meta=meta)
