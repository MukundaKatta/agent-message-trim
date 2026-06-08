"""Tests for agent-message-trim.

These tests use the Python standard-library ``unittest`` framework only — no
third-party dependencies are required. Run them with::

    python3 -m unittest discover -s tests
"""

import os
import sys
import unittest

# Make the package importable when running from a checkout without installing.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from agent_message_trim import (  # noqa: E402
    AgentMessageTrimError,
    TrimResult,
    estimate_tokens,
    trim_messages,
    trim_to_fit,
)
from agent_message_trim.core import _group_pairs  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

def make_msg(role, content):
    return {"role": role, "content": content}


def make_tool_use(tool_id, name="search"):
    return {
        "role": "assistant",
        "content": [
            {"type": "tool_use", "id": tool_id, "name": name, "input": {"q": "test"}}
        ],
    }


def make_tool_result(tool_id, result="ok"):
    return {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": tool_id, "content": result}
        ],
    }


def orphaned_tool_results(messages):
    """Return tool_use_ids referenced by tool_results that lack a tool_use."""
    use_ids = set()
    result_ids = set()
    for m in messages:
        content = m.get("content", "")
        if isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "tool_use":
                    use_ids.add(block["id"])
                if block.get("type") == "tool_result":
                    result_ids.add(block["tool_use_id"])
    return result_ids - use_ids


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

class EstimateTokensTest(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(estimate_tokens("hello"), 2)  # (5+3)//4 = 2

    def test_empty_returns_minimum_one(self):
        self.assertEqual(estimate_tokens(""), 1)

    def test_long(self):
        self.assertEqual(estimate_tokens("a" * 400), 100)

    def test_monotonic(self):
        self.assertLessEqual(estimate_tokens("ab"), estimate_tokens("abcdefgh"))


# ---------------------------------------------------------------------------
# TrimResult
# ---------------------------------------------------------------------------

class TrimResultTest(unittest.TestCase):
    def test_kept_count_matches_original_when_nothing_dropped(self):
        result = trim_messages(SIMPLE, max_tokens=10000)
        self.assertEqual(result.kept_count, result.original_count)

    def test_is_dataclass_instance(self):
        result = trim_messages(SIMPLE, max_tokens=10000)
        self.assertIsInstance(result, TrimResult)


# ---------------------------------------------------------------------------
# No trimming needed
# ---------------------------------------------------------------------------

class FitsWithoutTrimTest(unittest.TestCase):
    def test_fits(self):
        result = trim_messages(SIMPLE, max_tokens=10000)
        self.assertTrue(result.ok)
        self.assertEqual(result.dropped_count, 0)
        self.assertEqual(result.messages, SIMPLE)

    def test_token_count_positive(self):
        result = trim_messages(SIMPLE, max_tokens=10000)
        self.assertGreater(result.token_count, 0)

    def test_empty_messages(self):
        result = trim_messages([], max_tokens=1000)
        self.assertTrue(result.ok)
        self.assertEqual(result.messages, [])
        self.assertEqual(result.dropped_count, 0)
        self.assertEqual(result.original_count, 0)

    def test_single_message_fits(self):
        result = trim_messages([make_msg("user", "hi")], max_tokens=1000)
        self.assertTrue(result.ok)
        self.assertEqual(len(result.messages), 1)

    def test_returned_list_is_a_copy(self):
        # Mutating the result must not corrupt the caller's input list.
        original = list(SIMPLE)
        result = trim_messages(SIMPLE, max_tokens=10000)
        result.messages.append(make_msg("user", "extra"))
        self.assertEqual(SIMPLE, original)


# ---------------------------------------------------------------------------
# drop_oldest strategy
# ---------------------------------------------------------------------------

class DropOldestTest(unittest.TestCase):
    def test_drops_from_front(self):
        result = trim_messages(SIMPLE, max_tokens=30, strategy="drop_oldest")
        self.assertFalse(result.ok)
        self.assertGreater(result.dropped_count, 0)
        # Kept messages should be a suffix of SIMPLE.
        self.assertEqual(result.messages, SIMPLE[-len(result.messages):])

    def test_fits_in_budget(self):
        result = trim_messages(SIMPLE, max_tokens=30, strategy="drop_oldest")
        self.assertLessEqual(result.token_count, 30)

    def test_original_count(self):
        result = trim_messages(SIMPLE, max_tokens=30, strategy="drop_oldest")
        self.assertEqual(result.original_count, len(SIMPLE))

    def test_kept_plus_dropped_equals_original(self):
        result = trim_messages(SIMPLE, max_tokens=30, strategy="drop_oldest")
        self.assertEqual(
            result.kept_count + result.dropped_count, result.original_count
        )


# ---------------------------------------------------------------------------
# drop_middle strategy
# ---------------------------------------------------------------------------

class DropMiddleTest(unittest.TestCase):
    def test_fits_and_not_ok(self):
        result = trim_messages(SIMPLE, max_tokens=30, strategy="drop_middle")
        self.assertFalse(result.ok)
        self.assertLessEqual(result.token_count, 30)

    def test_fits_in_tighter_budget(self):
        result = trim_messages(SIMPLE, max_tokens=25, strategy="drop_middle")
        self.assertLessEqual(result.token_count, 25)

    def test_keeps_some_messages(self):
        result = trim_messages(SIMPLE, max_tokens=25, strategy="drop_middle")
        self.assertGreater(len(result.messages), 0)

    def test_keeps_first_and_last_when_trimming(self):
        # drop_middle pins the opening and most-recent turns and removes from
        # the interior, so both endpoints survive whenever the budget allows.
        result = trim_messages(SIMPLE, max_tokens=18, strategy="drop_middle")
        self.assertLess(len(result.messages), len(SIMPLE))
        self.assertEqual(result.messages[0], SIMPLE[0])
        self.assertEqual(result.messages[-1], SIMPLE[-1])

    def test_drops_from_the_middle(self):
        # A middle message should be dropped before either endpoint.
        result = trim_messages(SIMPLE, max_tokens=24, strategy="drop_middle")
        self.assertLess(len(result.messages), len(SIMPLE))
        self.assertIn(SIMPLE[0], result.messages)
        self.assertIn(SIMPLE[-1], result.messages)
        self.assertNotIn(SIMPLE[2], result.messages)  # the centre turn goes first

    def test_kept_messages_preserve_relative_order(self):
        result = trim_messages(SIMPLE, max_tokens=24, strategy="drop_middle")
        kept_positions = [SIMPLE.index(m) for m in result.messages]
        self.assertEqual(kept_positions, sorted(kept_positions))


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


class SystemPinningTest(unittest.TestCase):
    def test_keep_system_preserves_system_msg(self):
        result = trim_messages(SYSTEM_MSGS, max_tokens=25, keep_system=True)
        self.assertTrue(any(m["role"] == "system" for m in result.messages))

    def test_keep_system_false_treats_system_as_trimmable(self):
        result = trim_messages(SYSTEM_MSGS, max_tokens=20, keep_system=False)
        self.assertLessEqual(result.token_count, 20)

    def test_system_always_first_when_kept(self):
        result = trim_messages(SYSTEM_MSGS, max_tokens=25, keep_system=True)
        if result.messages:
            self.assertEqual(result.messages[0]["role"], "system")

    def test_system_plus_one_message_fits(self):
        msgs = [make_msg("system", "You are helpful."), make_msg("user", "hi")]
        result = trim_messages(msgs, max_tokens=10000, keep_system=True)
        self.assertTrue(result.ok)
        self.assertEqual(len(result.messages), 2)

    def test_system_alone_exceeds_budget(self):
        # A huge system prompt with a tiny budget: system kept, ok=False.
        msgs = [
            make_msg("system", "x" * 4000),
            make_msg("user", "hi"),
        ]
        result = trim_messages(msgs, max_tokens=10, keep_system=True)
        self.assertFalse(result.ok)
        self.assertEqual(result.messages[0]["role"], "system")


# ---------------------------------------------------------------------------
# Tool use / tool result pairing
# ---------------------------------------------------------------------------

TOOL_MSGS = [
    make_msg("user", "please search for python"),
    make_tool_use("call_001"),
    make_tool_result("call_001", "Python is a language"),
    make_msg("assistant", "Python is a programming language."),
]


class ToolPairTest(unittest.TestCase):
    def test_pair_kept_together_with_large_budget(self):
        result = trim_messages(TOOL_MSGS, max_tokens=10000)
        self.assertTrue(result.ok)
        self.assertEqual(len(result.messages), 4)

    def test_no_orphaned_results_when_tight(self):
        result = trim_messages(TOOL_MSGS, max_tokens=15, strategy="drop_oldest")
        self.assertEqual(orphaned_tool_results(result.messages), set())

    def test_budget_respected(self):
        result = trim_messages(TOOL_MSGS, max_tokens=15, strategy="drop_oldest")
        self.assertLessEqual(result.token_count, 15)

    def test_multiple_pairs_kept_with_large_budget(self):
        msgs = [
            make_msg("user", "start"),
            make_tool_use("call_A"),
            make_tool_result("call_A", "result A"),
            make_tool_use("call_B"),
            make_tool_result("call_B", "result B"),
            make_msg("assistant", "done"),
        ]
        result = trim_messages(msgs, max_tokens=10000)
        self.assertTrue(result.ok)
        self.assertEqual(len(result.messages), 6)

    def test_multiple_pairs_no_orphans_when_trimmed(self):
        msgs = [
            make_msg("user", "start"),
            make_tool_use("call_A"),
            make_tool_result("call_A", "result A"),
            make_tool_use("call_B"),
            make_tool_result("call_B", "result B"),
            make_msg("assistant", "done"),
        ]
        result = trim_messages(msgs, max_tokens=25, strategy="drop_oldest")
        self.assertEqual(orphaned_tool_results(result.messages), set())

    def test_drop_middle_keeps_pairs_intact(self):
        msgs = [
            make_msg("user", "start"),
            make_tool_use("call_A"),
            make_tool_result("call_A", "result A"),
            make_tool_use("call_B"),
            make_tool_result("call_B", "result B"),
            make_msg("assistant", "done"),
        ]
        # Budget large enough to be feasible but tight enough to drop a pair:
        # group costs are [7, 49, 49, 8]; 70 fits first+last+one pair.
        result = trim_messages(msgs, max_tokens=70, strategy="drop_middle")
        self.assertGreater(result.dropped_count, 0)
        self.assertEqual(orphaned_tool_results(result.messages), set())


# ---------------------------------------------------------------------------
# Regression: tool_use and tool_result separated by an intervening message
# ---------------------------------------------------------------------------

class NonAdjacentPairTest(unittest.TestCase):
    """A tool_use and its tool_result may be separated by other messages.

    Earlier the pairing logic only scanned the message immediately after a
    tool_use, so an intervening message broke the pair into two groups and
    trimming could drop the tool_use while keeping its tool_result, producing
    an orphaned tool_result that is invalid for Anthropic-style APIs. The
    id-based grouping must keep them together regardless of position.
    """

    def _conversation(self):
        return [
            {"role": "user", "content": "kick things off"},
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "a",
                     "name": "x", "input": {"q": "long query " * 30}}
                ],
            },
            {"role": "assistant", "content": "some intervening reasoning"},
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "a", "content": "ok"}
                ],
            },
            {"role": "assistant", "content": "final answer"},
        ]

    def test_grouped_together_despite_intervening_message(self):
        groups = _group_pairs(self._conversation())
        # Exactly one group contains both the tool_use and the tool_result.
        for g in groups:
            has_use = any(
                isinstance(b, dict) and b.get("type") == "tool_use"
                for m in g
                for b in (m["content"] if isinstance(m["content"], list) else [])
            )
            has_result = any(
                isinstance(b, dict) and b.get("type") == "tool_result"
                for m in g
                for b in (m["content"] if isinstance(m["content"], list) else [])
            )
            if has_use or has_result:
                self.assertTrue(
                    has_use and has_result,
                    "tool_use and tool_result must share a group",
                )

    def test_intervening_message_not_swept_into_tool_group(self):
        # The plain intervening message is its own group, not part of the pair.
        groups = _group_pairs(self._conversation())
        for g in groups:
            contents = [m.get("content") for m in g]
            if "some intervening reasoning" in contents:
                self.assertEqual(len(g), 1)

    def test_no_orphans_drop_oldest(self):
        result = trim_messages(self._conversation(), max_tokens=40,
                               strategy="drop_oldest")
        self.assertEqual(orphaned_tool_results(result.messages), set())

    def test_no_orphans_drop_middle(self):
        result = trim_messages(self._conversation(), max_tokens=40,
                               strategy="drop_middle")
        self.assertEqual(orphaned_tool_results(result.messages), set())

    def test_ordering_preserved_when_all_kept(self):
        convo = self._conversation()
        result = trim_messages(convo, max_tokens=100000)
        self.assertEqual(result.messages, convo)


# ---------------------------------------------------------------------------
# Custom token counter
# ---------------------------------------------------------------------------

class CustomCounterTest(unittest.TestCase):
    def test_constant_one_fits(self):
        result = trim_messages(SIMPLE, max_tokens=10000, count_tokens=lambda _: 1)
        self.assertTrue(result.ok)

    def test_constant_large_forces_drops(self):
        result = trim_messages(SIMPLE, max_tokens=50, count_tokens=lambda _: 100)
        self.assertGreater(result.dropped_count, 0)


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------

class ErrorHandlingTest(unittest.TestCase):
    def test_unknown_strategy_raises(self):
        with self.assertRaises(AgentMessageTrimError) as ctx:
            trim_messages(SIMPLE, max_tokens=1000, strategy="random")
        self.assertIn("unknown strategy", str(ctx.exception))


# ---------------------------------------------------------------------------
# trim_to_fit convenience wrapper
# ---------------------------------------------------------------------------

class TrimToFitTest(unittest.TestCase):
    def test_returns_list_unchanged_when_fits(self):
        result = trim_to_fit(SIMPLE, max_tokens=10000)
        self.assertIsInstance(result, list)
        self.assertEqual(result, SIMPLE)

    def test_returns_trimmed_list(self):
        result = trim_to_fit(SIMPLE, max_tokens=25)
        self.assertIsInstance(result, list)
        self.assertLess(len(result), len(SIMPLE))

    def test_passes_kwargs_through(self):
        result = trim_to_fit(SIMPLE, max_tokens=30, strategy="drop_middle")
        self.assertIsInstance(result, list)


# ---------------------------------------------------------------------------
# Content as list of blocks
# ---------------------------------------------------------------------------

class ListContentTest(unittest.TestCase):
    def test_text_block_tokens_counted(self):
        msg = {
            "role": "assistant",
            "content": [{"type": "text", "text": "Here is the answer."}],
        }
        result = trim_messages([msg], max_tokens=10000)
        self.assertTrue(result.ok)
        self.assertGreater(result.token_count, 0)

    def test_mixed_content_blocks(self):
        msg = {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Searching..."},
                {"type": "tool_use", "id": "x1", "name": "web", "input": {}},
            ],
        }
        result_msg = {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "x1", "content": "done"}],
        }
        result = trim_messages([msg, result_msg], max_tokens=10000)
        self.assertTrue(result.ok)

    def test_inline_tool_use_and_result_never_orphaned(self):
        # tool_use is inline with text; under tight budget the whole pair drops.
        msg = {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Searching for a rather long thing " * 10},
                {"type": "tool_use", "id": "x1", "name": "web", "input": {}},
            ],
        }
        result_msg = {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "x1", "content": "done"}],
        }
        tail = make_msg("assistant", "final")
        result = trim_messages([msg, result_msg, tail], max_tokens=20,
                               strategy="drop_oldest")
        self.assertEqual(orphaned_tool_results(result.messages), set())


if __name__ == "__main__":
    unittest.main()
