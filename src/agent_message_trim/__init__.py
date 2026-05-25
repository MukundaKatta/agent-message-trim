"""agent-message-trim: trim conversation history to fit a token budget."""

from .core import (
    AgentMessageTrimError,
    TrimResult,
    estimate_tokens,
    trim_messages,
    trim_to_fit,
)

__all__ = [
    "AgentMessageTrimError",
    "TrimResult",
    "estimate_tokens",
    "trim_messages",
    "trim_to_fit",
]
