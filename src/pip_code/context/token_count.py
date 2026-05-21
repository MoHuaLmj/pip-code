"""Pluggable token counting with tiktoken + char-weighted fallback."""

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
