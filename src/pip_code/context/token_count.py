"""Pluggable token counting for text, messages, and tool schemas."""

import json
from typing import Callable

# ── optional tiktoken ──────────────────────────────────────────────
try:
    import tiktoken
    _TIKTOKEN_AVAILABLE = True
except ImportError:
    _TIKTOKEN_AVAILABLE = False

_TIKTOKEN_ENCODING = {
    "deepseek": "cl100k_base",
    "openai": "gpt2",
    "gpt-4": "cl100k_base",
    "gpt-3.5": "cl100k_base",
    "claude": "cl100k_base",
}

# ── CJK ranges for char-weighted fallback ──────────────────────────
_CJK_RANGES = [
    (0x4E00, 0x9FFF),   # CJK Unified Ideographs
    (0x3400, 0x4DBF),   # CJK Unified Ideographs Extension A
    (0x20000, 0x2A6DF),  # CJK Unified Ideographs Extension B
    (0xF900, 0xFAFF),   # CJK Compatibility Ideographs
]


def _is_cjk(cp: int) -> bool:
    for lo, hi in _CJK_RANGES:
        if lo <= cp <= hi:
            return True
    return False


def estimate_tokens(text: str) -> int:
    """Char-weighted fallback: ASCII x0.25, CJK x0.6, other x0.5."""
    if not text:
        return 0
    count = 0.0
    for ch in text:
        if ch.isascii():
            count += 0.25
        elif _is_cjk(ord(ch)):
            count += 0.6
        else:
            count += 0.5
    return max(1, int(count))


def get_token_counter(model_name: str = "") -> Callable[[str], list[int]] | None:
    """Return tiktoken encoder if available for this model, else None."""
    if not _TIKTOKEN_AVAILABLE:
        return None
    provider = model_name.split("/")[0].lower() if "/" in model_name else model_name.lower()
    encoding_name = "cl100k_base"
    for key, enc in _TIKTOKEN_ENCODING.items():
        if key in provider:
            encoding_name = enc
            break
    try:
        return tiktoken.get_encoding(encoding_name).encode
    except Exception:
        return None


def count_tokens(text: str, model_name: str = "") -> int:
    """Unified token counting. Uses tiktoken when available, char-weighted fallback."""
    if not text:
        return 0
    encoder = get_token_counter(model_name)
    if encoder is not None:
        try:
            return len(encoder(text))
        except Exception:
            pass
    return estimate_tokens(text)


def _as_text(value) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except Exception:
        return str(value)


def count_message_tokens(message, model_name: str = "") -> int:
    """Count content plus tool-call and provider reasoning metadata."""
    parts = [_as_text(getattr(message, "content", "") or "")]
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        parts.append(_as_text(tool_calls))
    additional = getattr(message, "additional_kwargs", {}) or {}
    if additional.get("reasoning_content"):
        parts.append(_as_text(additional["reasoning_content"]))
    return count_tokens("\n".join(parts), model_name=model_name)


def count_messages_tokens(messages: list, model_name: str = "") -> int:
    return sum(count_message_tokens(message, model_name) for message in messages)


def estimate_tool_schema_tokens(tool, model_name: str = "") -> int:
    parts = [getattr(tool, "name", ""), getattr(tool, "description", "") or ""]
    schema = getattr(tool, "tool_call_schema", None) or getattr(tool, "args_schema", None)
    if schema is not None:
        try:
            schema_value = schema if isinstance(schema, dict) else schema.model_json_schema()
            parts.append(json.dumps(schema_value, ensure_ascii=False))
        except Exception:
            pass
    return count_tokens(" ".join(parts), model_name=model_name)
