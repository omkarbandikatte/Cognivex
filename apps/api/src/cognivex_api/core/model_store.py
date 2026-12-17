"""File-based model store: versioned artefacts + metadata per tenant.

Layout: <model_dir>/<tenant_id>/<name>/<version>/{model.joblib, meta.json}

Security: joblib/pickle files execute code when loaded, so a tampered file is remote code
execution. We only load from our own directory, and we verify a SHA-256 digest recorded at save
time before unpickling, plus an HMAC signature when a signing key is configured (Phase 14).
Phase 13 adds a registry (stages, lineage) on top of this store.
"""

import hashlib
import hmac
import json
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib

from cognivex_api.core.observability import span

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
    """Versions are immutable once written, so loaded models are cached by
    (tenant, name, version) in a bounded LRU. Measured in Phase 13: unpickling + checksum cost
    13 ms of a 48 ms churn-scoring request. The checksum is verified on first load; a later
    on-disk tamper would only take effect after eviction or restart, when it is checked again."""

    def __init__(
        self, root: str | Path, cache_size: int = 32, signing_key: bytes | None = None
    ) -> None:
        self.root = Path(root)
        self.signing_key = signing_key
        self.cache_size = cache_size
        self._cache: OrderedDict[tuple[int, str, str], StoredModel] = OrderedDict()
        self._lock = threading.Lock()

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
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        full_meta = {**meta, "version": version, "sha256": digest, "name": name}
        if self.signing_key is not None:
            full_meta["signature"] = self._sign(name, version, data)
        (target / "meta.json").write_text(json.dumps(full_meta, indent=2, default=str))
        return version

    def _sign(self, name: str, version: str, data: bytes) -> str:
        # name and version are bound into the MAC, so a validly signed file can't be swapped
        # in under another model's name or version
        if self.signing_key is None:
            raise RuntimeError("no signing key configured")
        msg = f"{name}|{version}|".encode() + hashlib.sha256(data).digest()
        return hmac.new(self.signing_key, msg, hashlib.sha256).hexdigest()

    def latest_version(self, tenant_id: int, name: str) -> str:
        base = self._dir(tenant_id, name)
        versions = sorted(p.name for p in base.glob("*") if (p / "meta.json").exists())
        if not versions:
            raise ModelNotFoundError(f"no trained '{name}' model for this tenant")
        return versions[-1]

    def load(self, tenant_id: int, name: str, version: str | None = None) -> StoredModel:
        with span(f"model_load.{name}"):
            return self._load(tenant_id, name, version)

    def versions(self, tenant_id: int, name: str) -> list[str]:
        base = self._dir(tenant_id, name)
        return sorted(p.name for p in base.glob("*") if (p / "meta.json").exists())

    def meta(self, tenant_id: int, name: str, version: str) -> dict[str, Any]:
        if version not in self.versions(tenant_id, name):  # also blocks traversal via version
            raise ModelNotFoundError(f"no '{name}' version {version!r} for this tenant")
        meta: dict[str, Any] = json.loads(
            (self._dir(tenant_id, name) / version / "meta.json").read_text()
        )
        return meta

    def _load(self, tenant_id: int, name: str, version: str | None) -> StoredModel:
        if version is not None and version not in self.versions(tenant_id, name):
            raise ModelNotFoundError(f"no '{name}' version {version!r} for this tenant")
        version = version or self.latest_version(tenant_id, name)
        key = (int(tenant_id), name, version)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        target = self._dir(tenant_id, name) / version
        meta = json.loads((target / "meta.json").read_text())
        path = target / "model.joblib"
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != meta["sha256"]:
            raise ModelIntegrityError(f"checksum mismatch for {name}:{version}")
        if self.signing_key is not None:
            # A checksum stored NEXT TO the file proves nothing to an attacker who can write
            # both files. The HMAC needs the secret key, which never touches the model volume.
            expected = self._sign(name, version, data)
            if not hmac.compare_digest(expected, str(meta.get("signature", ""))):
                raise ModelIntegrityError(f"invalid or missing signature for {name}:{version}")
        stored = StoredModel(model=joblib.load(path), meta=meta)
        with self._lock:
            self._cache[key] = stored
            if len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)  # evict least recently used
        return stored
