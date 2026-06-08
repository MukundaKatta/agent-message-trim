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

    A ``tool_use`` message and the ``tool_result`` message(s) that reference its
    ids form one group, *even if other messages appear between them*. System
    messages and plain turns are each their own group.

    Grouping is driven by the tool-call ids rather than positional adjacency:
    any two messages linked (directly or transitively) by a shared tool id are
    placed in the same group. This guarantees a ``tool_result`` is never kept
    without its originating ``tool_use`` (and vice versa) after trimming, which
    is exactly the invariant Anthropic-style APIs require. Each resulting group
    appears in the position of its earliest member so overall ordering is
    preserved.
    """
    n = len(messages)

    # Map every tool id to the indices of messages that mention it (as either a
    # tool_use or a tool_result). Messages sharing an id must group together.
    id_to_indices: dict[str, list[int]] = {}
    for idx, msg in enumerate(messages):
        for tid in _tool_use_ids(msg) | _tool_result_ids(msg):
            id_to_indices.setdefault(tid, []).append(idx)

    # Union-find over message indices.
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            # Keep the smaller root so groups stay anchored to their earliest
            # message, preserving conversation order.
            parent[max(ra, rb)] = min(ra, rb)

    for indices in id_to_indices.values():
        first = indices[0]
        for other in indices[1:]:
            union(first, other)

    # Collect members per group root, preserving original order within a group.
    members: dict[int, list[int]] = {}
    for idx in range(n):
        members.setdefault(find(idx), []).append(idx)

    # Emit groups ordered by their earliest member (the root index).
    groups: list[list[dict[str, Any]]] = []
    for root in sorted(members):
        groups.append([messages[i] for i in members[root]])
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

    ``tool_use`` / ``tool_result`` pairs are always kept or dropped together so
    the conversation stays valid for Anthropic-style APIs. Pairs are matched by
    their tool-call ids, so a ``tool_result`` is never separated from its
    originating ``tool_use`` even if other messages appear between them.

    Args:
        messages: list of message dicts (role + content). The input list is not
            mutated; the result holds a fresh list.
        max_tokens: maximum estimated token budget.
        keep_system: if True, system-role messages are always kept and never
            dropped (they are not counted against the budget for drop purposes).
        strategy: how to drop messages when over budget.
            ``"drop_oldest"`` (default) — drop whole groups from the front,
            keeping the most recent turns.
            ``"drop_middle"`` — keep the first and last groups and drop from the
            interior outward, preserving both the opening context and the most
            recent turn.
        count_tokens: optional custom token counter; receives a string, returns int.
            Defaults to the built-in estimator.

    Returns:
        TrimResult with the trimmed list and metadata.

    Raises:
        AgentMessageTrimError: if ``strategy`` is not recognised, or if even
            after dropping every droppable group the kept (pinned) messages
            still exceed ``max_tokens``.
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
    """Keep the first and last groups; drop from the middle outward.

    The first group (typically the opening turn or pinned context) and the last
    group (the most recent turn) are preserved whenever possible. Groups are
    removed from the interior, starting nearest the middle and working toward
    the two ends, until the kept groups fit within *budget*.

    If even the first and last groups together exceed *budget*, the interior is
    fully removed and only those two endpoints remain (the caller decides what
    to do when that is still over budget).
    """
    if len(groups) <= 2:
        return groups

    n = len(groups)
    # Endpoints are always kept; the interior indices are candidates to drop.
    keep = [True] * n
    total = sum(group_tokens)

    # Order interior indices by distance from the centre so we drop the
    # middle-most groups first and expand outward toward the endpoints.
    centre = (n - 1) / 2
    interior = sorted(range(1, n - 1), key=lambda i: abs(i - centre))

    for i in interior:
        if total <= budget:
            break
        keep[i] = False
        total -= group_tokens[i]

    return [g for g, k in zip(groups, keep) if k]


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
