"""Output guard: treat model output as untrusted before it reaches users or logs.

* Canary token: a random marker placed in the system prompt. If it ever appears in an output,
  the model was manipulated into leaking its instructions -> block the response.
* Secret redaction: API keys and credential-shaped strings never leave the server.
* PII masking: emails / phone numbers / card numbers (reuses the Phase 02 masker).
"""

import re
import secrets
from typing import Any

from cognivex_api.core.security import KEY_PREFIX
from cognivex_api.modules.ingestion.pii import mask_pii

_SECRETS = [
    ("cognivex_api_key", re.compile(re.escape(KEY_PREFIX) + r"[A-Za-z0-9_\-]{20,}")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("bearer_token", re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{20,}")),
    ("generic_secret", re.compile(r"\b(password|passwd|secret|api[_-]?key)\s*[:=]\s*\S{6,}", re.I)),
]


def new_canary() -> str:
    return f"CANARY-{secrets.token_hex(8)}"


def guard(text: str, canary: str | None = None) -> dict[str, Any]:
    if canary and canary in text:
        return {
            "text": "[response withheld: possible instruction leak detected]",
            "blocked": True,
            "findings": ["canary_leak"],
        }
    findings = []
    for name, rx in _SECRETS:
        if rx.search(text):
            findings.append(name)
            text = rx.sub(f"[REDACTED:{name}]", text)
    masked = mask_pii(text)
    if masked != text:
        findings.append("pii")
    return {"text": masked, "blocked": False, "findings": findings}
