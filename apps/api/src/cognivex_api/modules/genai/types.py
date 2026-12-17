"""Provider-neutral message and completion types (the gateway's internal contract).

Every provider adapter translates to and from these types. Application code never depends on
a vendor SDK, so swapping or adding providers doesn't touch business logic.
"""

from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["system", "user", "assistant", "tool"]


@dataclass(frozen=True)
class Message:
    role: Role
    content: str
    tool_call_id: str | None = None


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON schema


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class Usage:
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class Completion:
    text: str
    provider: str
    model: str
    usage: Usage
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = "stop"


class ProviderError(Exception):
    """Raised by adapters. `retryable` separates transient faults (timeouts, 429, 5xx) from
    permanent ones (bad request, auth). Never retry a permanent fault."""

    def __init__(self, message: str, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable
