"""Context budgeting.

Counts are a conservative character estimate, ceil(characters / 3), not tokenizer
counts. The estimate is intentionally high so the prompt is trimmed before it
overflows the configured context. The system text, problem card, and retrieval
are combined into one system message so a template that keeps only one system
message does not drop the problem.
"""

from __future__ import annotations

import math


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 3))


def estimate_messages(messages: list[dict]) -> int:
    total = 0
    for message in messages:
        total += estimate_tokens(message.get("content") or "")
        total += 4
    return total


def build_prompt_messages(
    system: str,
    problem_card: str,
    retrieval_blocks: list[str],
    history: list[dict],
    context_length: int,
    response_tokens: int,
) -> tuple[list[dict], int, str | None]:
    reserve = max(response_tokens, 32) + 32
    budget = context_length - reserve
    if budget < 128:
        return [], 0, "The context length is too small for a response."
    if not history or history[-1].get("role") != "user":
        return [], 0, "The latest turn is missing."
    latest = history[-1]
    older = history[:-1]

    def pack(blocks: list[str], kept_older: list[dict]) -> list[dict]:
        content = "\n\n".join([system, problem_card, *blocks])
        return [{"role": "system", "content": content}, *kept_older, latest]

    if estimate_messages(pack([], [])) > budget:
        return [], estimate_messages(pack([], [])), (
            "The problem statement does not fit in the context window. "
            "Shorten it, reduce retrieval, or raise the configured context length."
        )
    kept_blocks: list[str] = []
    for block in retrieval_blocks:
        if estimate_messages(pack(kept_blocks + [block], older)) <= budget:
            kept_blocks.append(block)
    kept_older: list[dict] = []
    for message in reversed(older):
        trial_older = [message, *kept_older]
        if estimate_messages(pack(kept_blocks, trial_older)) <= budget:
            kept_older = trial_older
        else:
            break
    messages = pack(kept_blocks, kept_older)
    warning = None
    if len(kept_blocks) < len(retrieval_blocks) or len(kept_older) < len(older):
        warning = (
            "Older turns or retrieved passages were trimmed to fit the context window. "
            "The current problem card was kept."
        )
    return messages, estimate_messages(messages), warning
