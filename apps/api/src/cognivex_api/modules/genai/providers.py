"""Provider adapters.

* `RuleBasedProvider`: a deterministic local stand-in model. It costs nothing, needs no
  network and gives repeatable tests. It honours the same contract as a real model: plain
  text, JSON for a schema, and tool calls. It is NOT intelligent. It exists so that every
  gateway mechanism (routing, fallback, repair, tools, streaming, caching, cost accounting)
  can be built and tested without paid APIs.
* `FlakyProvider` wraps another provider and fails on demand, to exercise retries and fallback.
* `OllamaProvider` calls a local Ollama server (free, open models) when
  `COGNIVEX_OLLAMA_URL` is set. It is disabled by default, so CI never needs it.
Prices are *hypothetical* USD per 1k tokens, used to demonstrate cost tracking. Every
provider here actually costs $0.
"""

import json
import re
import urllib.error
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Protocol

from cognivex_api.modules.genai.tokens import estimate_tokens
from cognivex_api.modules.genai.types import (
    Completion,
    Message,
    ProviderError,
    ToolCall,
    ToolSpec,
    Usage,
)


class Provider(Protocol):
    name: str
    model: str
    price_in: float
    price_out: float

    def complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        schema: dict[str, Any] | None = None,
        max_tokens: int = 256,
    ) -> Completion: ...

    def stream(self, messages: list[Message], max_tokens: int = 256) -> Iterator[str]: ...


SYNONYMS: dict[str, set[str]] = {
    "billing": {"charge", "charged", "invoice", "refund", "payment", "vat", "price", "statement"},
    "delivery": {
        "courier",
        "parcel",
        "shipping",
        "arrived",
        "tracking",
        "delivered",
        "late",
        "delivery",
    },
    "product_defect": {
        "broken",
        "defective",
        "faulty",
        "damaged",
        "leaking",
        "cracked",
        "failed",
        "overheats",
    },
    "account": {"login", "log", "password", "user", "access", "portal", "account"},
    "negative": {"unacceptable", "disappointed", "terrible", "angry", "worst", "now"},
    "positive": {"great", "thanks", "appreciate", "excellent", "quick"},
}
WORD = re.compile(r"[a-z0-9_]+")


def _words(text: str) -> set[str]:
    return set(WORD.findall(text.lower()))


# Function words carry no intent. Without this filter "Tell me a joke" matched the tool
# described as "open a ticket" through the word "a" (found by the Phase 11 agent probes).
STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "of",
        "to",
        "for",
        "in",
        "on",
        "at",
        "by",
        "with",
        "is",
        "are",
        "be",
        "me",
        "my",
        "i",
        "you",
        "it",
        "this",
        "that",
        "what",
        "how",
        "do",
        "does",
        "can",
        "please",
        "about",
        "from",
        "your",
        "our",
        "we",
    }
)


def _content_words(text: str) -> set[str]:
    return _words(text) - STOPWORDS


def _pick_enum(options: list[str], text: str) -> str:
    words = _words(text)
    scores = [(len(words & (SYNONYMS.get(o, set()) | {o})), -i, o) for i, o in enumerate(options)]
    best = max(scores)
    return best[2] if best[0] > 0 else options[-1] if "neutral" in options else options[0]


def _fill(schema: dict[str, Any], text: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    props: dict[str, Any] = schema.get("properties", {})
    defs: dict[str, Any] = schema.get("$defs", {})
    for name, spec in props.items():
        if "$ref" in spec:
            spec = defs[spec["$ref"].split("/")[-1]]
        kind = spec.get("type")
        if "enum" in spec:
            out[name] = _pick_enum(spec["enum"], text)
        elif kind == "boolean":
            out[name] = bool(_words(text) & {"urgent", "asap", "immediately", "now"})
        elif kind == "array":
            out[name] = re.findall(r"\b(?:EXT|ORD)-\d+\b|\b[A-Z]{3}-\d{4}\b", text)
        elif kind in {"number", "integer"}:
            m = re.search(r"[$£€]\s?([\d,]+(?:\.\d+)?)", text)
            out[name] = float(m.group(1).replace(",", "")) if m else 0.0
        else:
            first = re.split(r"(?<=[.!?])\s", text.strip(), maxsplit=1)[0]
            out[name] = first[:160]
    return out


def _data_block(text: str) -> str:
    m = re.search(r"<data>\n?(.*?)\n?</data>", text, re.S)
    return m.group(1) if m else text


@dataclass
class RuleBasedProvider:
    name: str = "local-rules"
    model: str = "rules-v1"
    price_in: float = 0.0005
    price_out: float = 0.0015
    malformed_json_first: bool = False
    _json_calls: int = 0

    def _usage(self, messages: list[Message], text: str) -> Usage:
        return Usage(sum(estimate_tokens(m.content) for m in messages), estimate_tokens(text))

    def complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        schema: dict[str, Any] | None = None,
        max_tokens: int = 256,
    ) -> Completion:
        last = messages[-1]
        if tools and last.role == "user":
            words = _content_words(last.content)
            ranked = sorted(
                ((len(words & _content_words(t.name + " " + t.description)), t) for t in tools),
                key=lambda st: -st[0],
            )
            if ranked and ranked[0][0] > 0:
                tool = ranked[0][1]
                args = {
                    k: v["default"]
                    for k, v in tool.parameters.get("properties", {}).items()
                    if "default" in v
                }
                horizon = re.search(r"\b(\d{1,2})\s*months?\b", last.content)
                if horizon and "horizon" in tool.parameters.get("properties", {}):
                    args["horizon"] = int(horizon.group(1))
                call = ToolCall(id=f"call_{len(messages)}", name=tool.name, arguments=args)
                return Completion(
                    "",
                    self.name,
                    self.model,
                    self._usage(messages, tool.name),
                    [call],
                    "tool_calls",
                )
        if last.role == "tool":
            text = f"Based on the tool result: {last.content[:400]}"
            return Completion(text, self.name, self.model, self._usage(messages, text))
        if schema is not None:
            self._json_calls += 1
            if self.malformed_json_first and self._json_calls == 1:
                text = '{"category": "billing", '  # truncated JSON to exercise repair
            else:
                user = next(
                    m.content
                    for m in reversed(messages)
                    if m.role == "user" and "<data>" in m.content
                )
                text = json.dumps(_fill(schema, _data_block(user)))
            return Completion(text, self.name, self.model, self._usage(messages, text))
        body = _data_block(last.content)
        sentences = re.split(r"(?<=[.!?])\s", body.strip())
        text = "Summary: " + " ".join(sentences[:2])[: max_tokens * 4]
        return Completion(text, self.name, self.model, self._usage(messages, text))

    def stream(self, messages: list[Message], max_tokens: int = 256) -> Iterator[str]:
        text = self.complete(messages, max_tokens=max_tokens).text
        for i, word in enumerate(text.split(" ")):
            yield word if i == 0 else " " + word


@dataclass
class FlakyProvider:
    inner: RuleBasedProvider
    failures: int = 1
    retryable: bool = True
    name: str = "flaky"
    model: str = "flaky-v1"
    price_in: float = 0.003
    price_out: float = 0.015
    calls: int = 0

    def complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        schema: dict[str, Any] | None = None,
        max_tokens: int = 256,
    ) -> Completion:
        self.calls += 1
        if self.calls <= self.failures:
            raise ProviderError("simulated upstream 503", retryable=self.retryable)
        c = self.inner.complete(messages, tools, schema, max_tokens)
        return Completion(c.text, self.name, self.model, c.usage, c.tool_calls, c.finish_reason)

    def stream(self, messages: list[Message], max_tokens: int = 256) -> Iterator[str]:
        self.calls += 1
        if self.calls <= self.failures:
            raise ProviderError("simulated upstream 503", retryable=self.retryable)
        yield from self.inner.stream(messages, max_tokens)


@dataclass
class OllamaProvider:  # pragma: no cover - needs a local Ollama server
    base_url: str
    model: str = "llama3.2:1b"
    name: str = "ollama"
    price_in: float = 0.0
    price_out: float = 0.0
    timeout: float = 60.0

    def __post_init__(self) -> None:
        if not self.base_url.startswith(("http://", "https://")):  # block file:// and friends
            raise ValueError("ollama_url must be http(s)")

    def complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        schema: dict[str, Any] | None = None,
        max_tokens: int = 256,
    ) -> Completion:
        payload: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "options": {"num_predict": max_tokens, "temperature": 0},
            "messages": [{"role": m.role, "content": m.content} for m in messages],
        }
        if schema is not None:
            payload["format"] = schema
        req = urllib.request.Request(  # noqa: S310 (scheme validated in __post_init__)
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310 (configured URL)
                data = json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            raise ProviderError(
                f"ollama HTTP {exc.code}", retryable=exc.code >= 500 or exc.code == 429
            ) from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise ProviderError(f"ollama unreachable: {exc}") from exc
        text = data["message"]["content"]
        usage = Usage(int(data.get("prompt_eval_count", 0)), int(data.get("eval_count", 0)))
        return Completion(text, self.name, self.model, usage)

    def stream(self, messages: list[Message], max_tokens: int = 256) -> Iterator[str]:
        yield self.complete(messages, max_tokens=max_tokens).text
