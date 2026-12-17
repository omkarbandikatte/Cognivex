"""The model gateway: one entry point for every LLM call in Cognivex.

    request -> route (task -> provider chain) -> cache? -> for each provider:
               circuit open? skip : retry(complete) -> success: record + cache
                                                    -> failure: next provider (fallback)
Structured output: ask for JSON with a schema, parse and validate with Pydantic, and on failure
send the validation error back to the model and ask again (bounded "repair" loop).
Streaming: fallback is only possible *before* the first chunk. Once bytes reach the client, a
mid-stream failure can't be hidden.
"""

import functools
import json
import re
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from cognivex_api.modules.genai.providers import Provider
from cognivex_api.modules.genai.resilience import CircuitBreaker, TTLCache, retry
from cognivex_api.modules.genai.tokens import fit_messages
from cognivex_api.modules.genai.types import Completion, Message, ProviderError, ToolSpec

M = TypeVar("M", bound=BaseModel)


class AllProvidersFailedError(Exception):
    def __init__(self, attempts: list[dict[str, Any]]) -> None:
        super().__init__(
            "all providers failed: " + "; ".join(f"{a['provider']}: {a['error']}" for a in attempts)
        )
        self.attempts = attempts


@dataclass
class GatewayResult:
    completion: Completion
    cached: bool
    latency_ms: float
    cost_usd: float
    attempts: list[dict[str, Any]] = field(default_factory=list)
    dropped_messages: int = 0


class Gateway:
    def __init__(
        self,
        providers: dict[str, Provider],
        routes: dict[str, list[str]],
        context_budget: int = 3000,
        cache: TTLCache | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        unknown = {p for chain in routes.values() for p in chain} - providers.keys()
        if unknown:
            raise ValueError(f"routes reference unknown providers: {sorted(unknown)}")
        self.providers, self.routes = providers, routes
        self.context_budget = context_budget
        self.cache = cache or TTLCache()
        self.breakers = {name: CircuitBreaker() for name in providers}
        self.sleep = sleep

    def chain(self, task: str) -> list[str]:
        return self.routes.get(task) or self.routes["default"]

    @staticmethod
    def cost(p: Provider, c: Completion) -> float:
        return round(
            c.usage.input_tokens / 1000 * p.price_in + c.usage.output_tokens / 1000 * p.price_out, 8
        )

    def complete(
        self,
        task: str,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        schema: dict[str, Any] | None = None,
        max_tokens: int = 256,
        use_cache: bool = True,
    ) -> GatewayResult:
        start = time.perf_counter()
        fitted, dropped = fit_messages(messages, self.context_budget)
        key = TTLCache.key(
            [
                task,
                [m.__dict__ for m in fitted],
                [t.__dict__ for t in tools or []],
                schema,
                max_tokens,
            ]
        )
        if use_cache and (hit := self.cache.get(key)) is not None:
            return GatewayResult(hit, True, (time.perf_counter() - start) * 1000, 0.0, [], dropped)
        attempts: list[dict[str, Any]] = []
        for name in self.chain(task):
            provider, breaker = self.providers[name], self.breakers[name]
            if not breaker.allow():
                attempts.append({"provider": name, "error": "circuit open"})
                continue
            try:
                c = retry(
                    functools.partial(provider.complete, fitted, tools, schema, max_tokens),
                    sleep=self.sleep,
                )
            except ProviderError as exc:
                breaker.failure()
                attempts.append({"provider": name, "error": str(exc)})
                continue
            breaker.success()
            attempts.append({"provider": name, "error": None})
            if use_cache and not c.tool_calls:
                self.cache.put(key, c)
            return GatewayResult(
                c,
                False,
                (time.perf_counter() - start) * 1000,
                self.cost(provider, c),
                attempts,
                dropped,
            )
        raise AllProvidersFailedError(attempts)

    def structured(
        self, task: str, messages: list[Message], model: type[M], max_repairs: int = 2
    ) -> tuple[M, list[GatewayResult]]:
        schema = model.model_json_schema()
        convo = list(messages)
        results: list[GatewayResult] = []
        for _ in range(max_repairs + 1):
            r = self.complete(task, convo, schema=schema, use_cache=not results)
            results.append(r)
            raw = r.completion.text.strip()
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)  # tolerate fenced output
            try:
                return model.model_validate(json.loads(raw)), results
            except (json.JSONDecodeError, ValidationError) as exc:
                convo += [
                    Message("assistant", r.completion.text),
                    Message(
                        "user",
                        f"That was not valid JSON for the schema: {str(exc)[:300]}. "
                        "Reply with only the corrected JSON object.",
                    ),
                ]
        raise ValueError(f"model output failed validation after {max_repairs} repairs")

    def stream(self, task: str, messages: list[Message], max_tokens: int = 256) -> Iterator[str]:
        fitted, _ = fit_messages(messages, self.context_budget)
        errors = []
        for name in self.chain(task):
            if not self.breakers[name].allow():
                continue
            it = self.providers[name].stream(fitted, max_tokens)
            try:
                first = next(it)
            except ProviderError as exc:  # safe to fall back: nothing sent yet
                self.breakers[name].failure()
                errors.append({"provider": name, "error": str(exc)})
                continue
            except StopIteration:
                return
            self.breakers[name].success()
            yield first
            yield from it
            return
        raise AllProvidersFailedError(errors)
