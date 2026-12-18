"""Token estimation and context-window budgeting (context engineering).

Real tokenisers vary by model; ~4 characters per token is a common English heuristic and is
good enough for *budgeting* (always keep a safety margin). Billing should use the provider's
reported usage, never the estimate.

Budget policy: system prompt is always kept; then the newest turns are kept until the budget is
spent (recency matters most in conversation); dropped turns are counted so callers can
summarise them instead of silently losing them.
"""

import math

from cognivex_api.modules.genai.types import Message


def estimate_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4))


class ContextOverflowError(Exception):
    """The newest message alone does not fit the context budget. Dropping it would send the
    model a prompt without the user's content, and the model would answer about nothing."""


def fit_messages(messages: list[Message], budget: int) -> tuple[list[Message], int]:
    system = [m for m in messages if m.role == "system"]
    rest = [m for m in messages if m.role != "system"]
    used = sum(estimate_tokens(m.content) for m in system)
    if used > budget:
        raise ValueError("system prompt alone exceeds the context budget")
    kept: list[Message] = []
    for m in reversed(rest):
        cost = estimate_tokens(m.content)
        if used + cost > budget:
            break
        kept.append(m)
        used += cost
    if rest and not kept:
        raise ContextOverflowError(
            f"input of ~{estimate_tokens(rest[-1].content)} tokens exceeds the context budget "
            f"of {budget} tokens; shorten it"
        )
    kept.reverse()
    return system + kept, len(rest) - len(kept)


def truncate_text(text: str, max_tokens: int) -> str:
    limit = max_tokens * 4
    return text if len(text) <= limit else text[: limit - 15] + " …[truncated]"
