# agent-message-trim

Trim LLM conversation history to fit a token budget — preserves tool_use/tool_result pairs.

Zero dependencies. Python 3.10+. MIT.

## Install

```bash
pip install agent-message-trim
```

## Usage

```python
from agent_message_trim import trim_messages, trim_to_fit

messages = load_my_conversation()  # list of {"role": ..., "content": ...}

result = trim_messages(messages, max_tokens=4000)
print(result.messages)       # trimmed list safe to send to the model
print(result.token_count)    # estimated tokens used
print(result.dropped_count)  # how many messages were removed
print(result.ok)             # True if nothing was dropped
```

## Keep system messages

```python
result = trim_messages(messages, max_tokens=4000, keep_system=True)
# system-role messages are always pinned and never dropped
```

## Strategies

```python
# Drop oldest messages first (default)
result = trim_messages(messages, max_tokens=4000, strategy="drop_oldest")

# Keep first and last, drop from the middle
result = trim_messages(messages, max_tokens=4000, strategy="drop_middle")
```

## Tool pair safety

`tool_use` and matching `tool_result` messages are always kept or dropped together so the conversation stays valid for Anthropic's API.

## Custom token counter

```python
import tiktoken

enc = tiktoken.encoding_for_model("gpt-4o")

def count(text: str) -> int:
    return len(enc.encode(text))

result = trim_messages(messages, max_tokens=4000, count_tokens=count)
```

## Just the list

```python
from agent_message_trim import trim_to_fit

trimmed = trim_to_fit(messages, max_tokens=4000)
```

## TrimResult

```python
@dataclass
class TrimResult:
    messages: list[dict]   # trimmed message list
    token_count: int        # estimated tokens
    original_count: int     # messages before trim
    dropped_count: int      # messages removed
    ok: bool                # True if nothing was dropped
    kept_count: int         # property: len(messages)
```

## License

MIT
