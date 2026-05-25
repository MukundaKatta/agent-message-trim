"""Trim conversation history to fit a token budget.

Preserves tool_use / tool_result pairs — they are always dropped together
or kept together so the conversation remains valid for Anthropic's API.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable


class AgentMessageTrimError(Exception):
    """Raised on unrecoverable trim failures."""


# ---------------------------------------------------------------------------
# Token estimation
# ---------------------------------------------------------------------------

def estimate_tokens(text: str) -> int:
    """Rough token count: 1 token ≈ 4 characters, minimum 1."""
    return max(1, (len(text) + 3) // 4)


def _content_text(content: Any) -> str:
    """Stringify message content for token estimation."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                # text block
                if block.get("type") == "text":
                    parts.append(block.get("text", ""))
                else:
                    # tool_use, tool_result, image, etc. — serialize the whole thing
                    parts.append(json.dumps(block))
            else:
                parts.append(str(block))
        return " ".join(parts)
    return json.dumps(content)


def _message_tokens(msg: dict[str, Any], counter: Callable[[str], int]) -> int:
    """Estimate tokens for a single message dict.

    Adds 4 tokens of overhead per message (role + framing).
    """
    role = msg.get("role", "")
    content = msg.get("content", "")
    return counter(role + " " + _content_text(content)) + 4


# ---------------------------------------------------------------------------
# Pair detection helpers
# ---------------------------------------------------------------------------

def _tool_use_ids(msg: dict[str, Any]) -> set[str]:
    """Return all tool_use IDs contained in a message."""
    content = msg.get("content", "")
    if not isinstance(content, list):
        return set()
    return {
        block["id"]
        for block in content
        if isinstance(block, dict) and block.get("type") == "tool_use" and "id" in block
    }


def _tool_result_ids(msg: dict[str, Any]) -> set[str]:
    """Return all tool_use_id values referenced in a tool_result message."""
    content = msg.get("content", "")
    if not isinstance(content, list):
        return set()
    return {
        block["tool_use_id"]
        for block in content
        if isinstance(block, dict) and block.get("type") == "tool_result" and "tool_use_id" in block
    }


def _group_pairs(messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group messages into atomic units that must be kept or dropped together.

    A tool_use message and its matching tool_result message(s) form one group.
    System messages and plain turns are each their own group.
    """
    groups: list[list[dict[str, Any]]] = []
    i = 0
    while i < len(messages):
        msg = messages[i]
        use_ids = _tool_use_ids(msg)
        if use_ids and i + 1 < len(messages):
            # Look ahead: next message(s) may be tool_result(s)
            group = [msg]
            j = i + 1
            remaining_ids = set(use_ids)
            while j < len(messages) and remaining_ids:
                result_ids = _tool_result_ids(messages[j])
                if result_ids & remaining_ids:
                    group.append(messages[j])
                    remaining_ids -= result_ids
                    j += 1
                else:
                    break
            groups.append(group)
            i = j
        else:
            groups.append([msg])
            i += 1
    return groups


# ---------------------------------------------------------------------------
# TrimResult
# ---------------------------------------------------------------------------

@dataclass
class TrimResult:
    """Result of a trim_messages call.

    Attributes:
        messages: the trimmed message list (safe to pass to the model).
        token_count: estimated token count of the trimmed list.
        original_count: number of messages before trimming.
        dropped_count: number of messages removed.
        ok: True if the list fit within the budget without dropping anything.
    """

    messages: list[dict[str, Any]]
    token_count: int
    original_count: int
    dropped_count: int
    ok: bool

    @property
    def kept_count(self) -> int:
        return len(self.messages)


# ---------------------------------------------------------------------------
# Core trim function
# ---------------------------------------------------------------------------

def trim_messages(
    messages: list[dict[str, Any]],
    max_tokens: int,
    *,
    keep_system: bool = True,
    strategy: str = "drop_oldest",
    count_tokens: Callable[[str], int] | None = None,
) -> TrimResult:
    """Trim a conversation to fit within *max_tokens*.

    Tool_use / tool_result pairs are always kept or dropped together so the
    conversation stays valid for Anthropic-style APIs.

    Args:
        messages: list of message dicts (role + content).
        max_tokens: maximum estimated token budget.
        keep_system: if True, system-role messages are always kept and never
            dropped (they are not counted against the budget for drop purposes).
        strategy: how to drop messages when over budget.
            ``"drop_oldest"`` (default) — drop from the front of the list.
            ``"drop_middle"`` — keep first and last groups, drop from the middle.
        count_tokens: optional custom token counter; receives a string, returns int.
            Defaults to the built-in estimator.

    Returns:
        TrimResult with the trimmed list and metadata.

    Raises:
        AgentMessageTrimError: if strategy is not recognised, or if even after
            dropping all non-system messages the budget cannot be met.
    """
    if strategy not in ("drop_oldest", "drop_middle"):
        raise AgentMessageTrimError(
            f"unknown strategy {strategy!r}; use 'drop_oldest' or 'drop_middle'"
        )

    counter = count_tokens if count_tokens is not None else estimate_tokens
    original_count = len(messages)

    # Separate pinned (system) messages from trimmable messages.
    pinned: list[dict[str, Any]] = []
    trimmable: list[dict[str, Any]] = []
    for m in messages:
        if keep_system and m.get("role") == "system":
            pinned.append(m)
        else:
            trimmable.append(m)

    pinned_tokens = sum(_message_tokens(m, counter) for m in pinned)

    # Compute remaining budget for trimmable messages.
    budget = max_tokens - pinned_tokens
    if budget <= 0:
        # System messages alone exceed budget — keep them anyway, warn via ok=False.
        return TrimResult(
            messages=list(pinned),
            token_count=pinned_tokens,
            original_count=original_count,
            dropped_count=len(trimmable),
            ok=False,
        )

    # Group trimmable messages into atomic pairs.
    groups = _group_pairs(trimmable)
    group_tokens = [
        sum(_message_tokens(m, counter) for m in g) for g in groups
    ]

    # Check if everything already fits.
    total = sum(group_tokens)
    if total <= budget:
        kept = list(pinned) + trimmable
        return TrimResult(
            messages=kept,
            token_count=pinned_tokens + total,
            original_count=original_count,
            dropped_count=0,
            ok=True,
        )

    # Drop groups until we fit.
    if strategy == "drop_oldest":
        kept_groups = _drop_oldest(groups, group_tokens, budget)
    else:
        kept_groups = _drop_middle(groups, group_tokens, budget)

    kept_trimmable = [m for g in kept_groups for m in g]
    kept_tokens = sum(_message_tokens(m, counter) for m in kept_trimmable)
    dropped = len(trimmable) - len(kept_trimmable)

    if pinned_tokens + kept_tokens > max_tokens:
        raise AgentMessageTrimError(
            f"cannot trim to {max_tokens} tokens; minimum is "
            f"{pinned_tokens + kept_tokens} even with all trimmable messages removed"
        )

    return TrimResult(
        messages=list(pinned) + kept_trimmable,
        token_count=pinned_tokens + kept_tokens,
        original_count=original_count,
        dropped_count=dropped,
        ok=dropped == 0,
    )


def _drop_oldest(
    groups: list[list[dict[str, Any]]],
    group_tokens: list[int],
    budget: int,
) -> list[list[dict[str, Any]]]:
    """Drop groups from the front until total fits in budget."""
    total = sum(group_tokens)
    start = 0
    while total > budget and start < len(groups):
        total -= group_tokens[start]
        start += 1
    return groups[start:]


def _drop_middle(
    groups: list[list[dict[str, Any]]],
    group_tokens: list[int],
    budget: int,
) -> list[list[dict[str, Any]]]:
    """Keep first and last groups; drop from the middle outward."""
    if not groups:
        return groups
    total = sum(group_tokens)
    lo, hi = 0, len(groups) - 1
    # Alternate dropping from the second-oldest and second-newest
    drop_from_lo = True
    while total > budget and lo < hi:
        if drop_from_lo:
            lo += 1
            total -= group_tokens[lo - 1]
        else:
            hi -= 1
            total -= group_tokens[hi + 1]
        drop_from_lo = not drop_from_lo
    return groups[lo : hi + 1]


# ---------------------------------------------------------------------------
# Convenience wrapper
# ---------------------------------------------------------------------------

def trim_to_fit(
    messages: list[dict[str, Any]],
    max_tokens: int,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """Like trim_messages but returns just the message list."""
    return trim_messages(messages, max_tokens, **kwargs).messages
