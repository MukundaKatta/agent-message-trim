"""Tests for agent-message-trim."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../src"))

import pytest
from agent_message_trim import (
    AgentMessageTrimError,
    TrimResult,
    estimate_tokens,
    trim_messages,
    trim_to_fit,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def make_msg(role: str, content: str) -> dict:
    return {"role": role, "content": content}


def make_tool_use(tool_id: str, name: str = "search") -> dict:
    return {
        "role": "assistant",
        "content": [
            {"type": "tool_use", "id": tool_id, "name": name, "input": {"q": "test"}}
        ],
    }


def make_tool_result(tool_id: str, result: str = "ok") -> dict:
    return {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": tool_id, "content": result}
        ],
    }


SIMPLE = [
    make_msg("user", "hello"),
    make_msg("assistant", "hi there"),
    make_msg("user", "how are you"),
    make_msg("assistant", "i am fine"),
    make_msg("user", "great"),
]


# ---------------------------------------------------------------------------
# estimate_tokens
# ---------------------------------------------------------------------------

def test_estimate_tokens_basic():
    assert estimate_tokens("hello") == 2  # (5+3)//4 = 2

def test_estimate_tokens_empty():
    assert estimate_tokens("") == 1  # minimum 1

def test_estimate_tokens_long():
    s = "a" * 400
    assert estimate_tokens(s) == 100


# ---------------------------------------------------------------------------
# TrimResult
# ---------------------------------------------------------------------------

def test_trim_result_kept_count():
    result = trim_messages(SIMPLE, max_tokens=10000)
    assert result.kept_count == result.original_count


# ---------------------------------------------------------------------------
# No trimming needed
# ---------------------------------------------------------------------------

def test_fits_without_trim():
    result = trim_messages(SIMPLE, max_tokens=10000)
    assert result.ok is True
    assert result.dropped_count == 0
    assert result.messages == SIMPLE


def test_fits_without_trim_token_count():
    result = trim_messages(SIMPLE, max_tokens=10000)
    assert result.token_count > 0


def test_empty_messages():
    result = trim_messages([], max_tokens=1000)
    assert result.ok is True
    assert result.messages == []
    assert result.dropped_count == 0


def test_single_message_fits():
    result = trim_messages([make_msg("user", "hi")], max_tokens=1000)
    assert result.ok is True
    assert len(result.messages) == 1


# ---------------------------------------------------------------------------
# drop_oldest strategy
# ---------------------------------------------------------------------------

def test_drop_oldest_drops_from_front():
    result = trim_messages(SIMPLE, max_tokens=30, strategy="drop_oldest")
    assert result.ok is False
    assert result.dropped_count > 0
    # Kept messages should be a suffix of SIMPLE
    assert result.messages == SIMPLE[-len(result.messages):]


def test_drop_oldest_fits_in_budget():
    result = trim_messages(SIMPLE, max_tokens=30, strategy="drop_oldest")
    assert result.token_count <= 30


def test_drop_oldest_original_count():
    result = trim_messages(SIMPLE, max_tokens=30, strategy="drop_oldest")
    assert result.original_count == len(SIMPLE)


def test_drop_oldest_kept_plus_dropped():
    result = trim_messages(SIMPLE, max_tokens=30, strategy="drop_oldest")
    assert result.kept_count + result.dropped_count == result.original_count


# ---------------------------------------------------------------------------
# drop_middle strategy
# ---------------------------------------------------------------------------

def test_drop_middle_strategy():
    result = trim_messages(SIMPLE, max_tokens=30, strategy="drop_middle")
    assert result.ok is False
    assert result.token_count <= 30


def test_drop_middle_fits_in_budget():
    result = trim_messages(SIMPLE, max_tokens=25, strategy="drop_middle")
    assert result.token_count <= 25


def test_drop_middle_keeps_some_messages():
    result = trim_messages(SIMPLE, max_tokens=25, strategy="drop_middle")
    assert len(result.messages) > 0


# ---------------------------------------------------------------------------
# System message pinning
# ---------------------------------------------------------------------------

SYSTEM_MSGS = [
    make_msg("system", "You are a helpful assistant."),
    make_msg("user", "hello"),
    make_msg("assistant", "hi there"),
    make_msg("user", "what time is it"),
    make_msg("assistant", "i don't know"),
]


def test_keep_system_preserves_system_msg():
    result = trim_messages(SYSTEM_MSGS, max_tokens=25, keep_system=True)
    assert any(m["role"] == "system" for m in result.messages)


def test_keep_system_false_drops_system():
    result = trim_messages(SYSTEM_MSGS, max_tokens=20, keep_system=False)
    # With small budget and keep_system=False, system message may be dropped
    # (it's treated as trimmable)
    assert result.token_count <= 20


def test_system_always_first_when_kept():
    result = trim_messages(SYSTEM_MSGS, max_tokens=25, keep_system=True)
    if result.messages:
        assert result.messages[0]["role"] == "system"


def test_system_plus_one_message():
    msgs = [
        make_msg("system", "You are helpful."),
        make_msg("user", "hi"),
    ]
    result = trim_messages(msgs, max_tokens=10000, keep_system=True)
    assert result.ok is True
    assert len(result.messages) == 2


# ---------------------------------------------------------------------------
# Tool use / tool result pairing
# ---------------------------------------------------------------------------

TOOL_MSGS = [
    make_msg("user", "please search for python"),
    make_tool_use("call_001"),
    make_tool_result("call_001", "Python is a language"),
    make_msg("assistant", "Python is a programming language."),
]


def test_tool_pair_kept_together():
    # Large budget — all kept
    result = trim_messages(TOOL_MSGS, max_tokens=10000)
    assert result.ok is True
    assert len(result.messages) == 4


def test_tool_pair_dropped_together_when_tight():
    # Tight budget — if the tool_use is dropped, tool_result must also be dropped
    result = trim_messages(TOOL_MSGS, max_tokens=15, strategy="drop_oldest")
    # Check that we never have a tool_result without its matching tool_use
    use_ids: set[str] = set()
    result_ids: set[str] = set()
    for m in result.messages:
        content = m.get("content", "")
        if isinstance(content, list):
            for block in content:
                if block.get("type") == "tool_use":
                    use_ids.add(block["id"])
                if block.get("type") == "tool_result":
                    result_ids.add(block["tool_use_id"])
    # Every tool_result must have a matching tool_use
    assert result_ids <= use_ids


def test_tool_pair_budget_respected():
    result = trim_messages(TOOL_MSGS, max_tokens=15, strategy="drop_oldest")
    assert result.token_count <= 15


def test_multiple_tool_pairs():
    msgs = [
        make_msg("user", "start"),
        make_tool_use("call_A"),
        make_tool_result("call_A", "result A"),
        make_tool_use("call_B"),
        make_tool_result("call_B", "result B"),
        make_msg("assistant", "done"),
    ]
    result = trim_messages(msgs, max_tokens=10000)
    assert result.ok is True
    assert len(result.messages) == 6


def test_multiple_tool_pairs_trim():
    msgs = [
        make_msg("user", "start"),
        make_tool_use("call_A"),
        make_tool_result("call_A", "result A"),
        make_tool_use("call_B"),
        make_tool_result("call_B", "result B"),
        make_msg("assistant", "done"),
    ]
    result = trim_messages(msgs, max_tokens=25, strategy="drop_oldest")
    # tool_B pair and final message should be kept
    result_ids: set[str] = set()
    use_ids: set[str] = set()
    for m in result.messages:
        content = m.get("content", "")
        if isinstance(content, list):
            for block in content:
                if block.get("type") == "tool_use":
                    use_ids.add(block["id"])
                if block.get("type") == "tool_result":
                    result_ids.add(block["tool_use_id"])
    assert result_ids <= use_ids


# ---------------------------------------------------------------------------
# Custom token counter
# ---------------------------------------------------------------------------

def test_custom_counter():
    # Counter that returns 1 for everything — should fit any budget >= 5+4*5=25
    result = trim_messages(SIMPLE, max_tokens=10000, count_tokens=lambda _: 1)
    assert result.ok is True


def test_custom_counter_tight():
    # Counter that returns 100 for everything — nothing fits in budget of 50
    result = trim_messages(SIMPLE, max_tokens=50, count_tokens=lambda _: 100)
    assert result.dropped_count > 0


# ---------------------------------------------------------------------------
# Unknown strategy
# ---------------------------------------------------------------------------

def test_unknown_strategy_raises():
    with pytest.raises(AgentMessageTrimError, match="unknown strategy"):
        trim_messages(SIMPLE, max_tokens=1000, strategy="random")


# ---------------------------------------------------------------------------
# trim_to_fit convenience
# ---------------------------------------------------------------------------

def test_trim_to_fit_returns_list():
    result = trim_to_fit(SIMPLE, max_tokens=10000)
    assert isinstance(result, list)
    assert result == SIMPLE


def test_trim_to_fit_trimmed():
    result = trim_to_fit(SIMPLE, max_tokens=25)
    assert isinstance(result, list)
    assert len(result) < len(SIMPLE)


# ---------------------------------------------------------------------------
# Content as list of blocks
# ---------------------------------------------------------------------------

def test_list_content_tokens_counted():
    msg = {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Here is the answer."},
        ],
    }
    result = trim_messages([msg], max_tokens=10000)
    assert result.ok is True
    assert result.token_count > 0


def test_mixed_content_blocks():
    msg = {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Searching..."},
            {"type": "tool_use", "id": "x1", "name": "web", "input": {}},
        ],
    }
    result_msg = {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "x1", "content": "done"},
        ],
    }
    result = trim_messages([msg, result_msg], max_tokens=10000)
    assert result.ok is True
