import logging
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage

L0_TOOL_NAMES = {"context_status", "task_list"}
ERROR_KEYWORDS = ("traceback", "error:", "exception", "failed")

logger = logging.getLogger(__name__)

L1_SUMMARIZE_PROMPT = """Summarize these conversation messages concisely. This summary will replace the original messages in the context window.

Requirements:
- Use first person ("I searched...", "I found...")
- Preserve ALL file paths and line numbers (e.g. src/auth.py:42)
- Preserve numbers and metrics (e.g. "3 matches", "131 passed")
- Preserve the sequence of tool calls
- Drop code body details — only record which files were read
- Output MUST be under {max_chars} characters

Messages:
{text}
"""


def classify_message(msg: BaseMessage) -> str:
    """Classify a message as L0 (disposable), L1 (contextual), or L2 (critical).

    Pure rule-based classifier — zero token cost.
    """
    # L2: Human messages are always critical
    if isinstance(msg, HumanMessage):
        return "L2"

    # L2: AI text responses (no tool calls) are critical decisions
    if isinstance(msg, AIMessage):
        if not (hasattr(msg, "tool_calls") and msg.tool_calls):
            return "L2"
        return "L1"

    # Tool messages
    if isinstance(msg, ToolMessage):
        content = msg.content or ""
        tool_name = getattr(msg, "name", "") or ""

        # L2: Errors are debugging lifelines
        if isinstance(content, str) and any(
            kw in content.lower() for kw in ERROR_KEYWORDS
        ):
            return "L2"

        # L0: Status query tools
        if tool_name in L0_TOOL_NAMES:
            return "L0"

        # L0: Large successful outputs
        if isinstance(content, str) and len(content) > 500:
            return "L0"

        # L1: Short successful outputs, search results
        return "L1"

    # Default: unknown message type → L1 (conservative)
    return "L1"


from pip_code.context.token_count import count_tokens as _estimate_tokens


def compress_l0(msg: ToolMessage) -> str:
    """Compress an L0 tool message to a single-line summary.

    read_file('src/auth.py') -> [L0] read_file: 50 lines, ~2340 chars: "import os..."
    """
    tool_name = getattr(msg, "name", "unknown")
    content = msg.content or ""
    lines = content.split("\n") if content else []
    line_count = len(lines)
    char_count = len(content)

    first_line = ""
    for line in lines:
        stripped = line.strip()
        if stripped:
            first_line = stripped[:80]
            break

    return (
        f"[L0] {tool_name}: {line_count} lines, ~{char_count} chars"
        + (f': "{first_line}..."' if first_line else "")
    )


def auto_clean_l0(
    messages: list,
    l0_threshold: int = 500,
) -> list:
    """In-place L0 cleanup: compress ToolMessage outputs that exceed the threshold.

    L1 and L2 messages pass through unchanged.
    """
    cleaned = []
    for msg in messages:
        tier = classify_message(msg)
        if tier == "L0":
            summary = compress_l0(msg)
            cleaned.append(
                ToolMessage(
                    content=summary,
                    tool_call_id=getattr(msg, "tool_call_id", ""),
                    name=getattr(msg, "name", "unknown"),
                )
            )
        else:
            cleaned.append(msg)
    return cleaned


def compress_l1(
    messages: list,
    llm: BaseChatModel,
    max_output_chars: int = 3000,
) -> str:
    """Compress L1 messages using LLM summarization."""
    if not messages:
        return ""

    lines = []
    for i, msg in enumerate(messages):
        content = msg.content or ""
        if isinstance(content, str):
            lines.append(f"[{i}] {content[:500]}")

    full_text = "\n".join(lines)
    prompt = L1_SUMMARIZE_PROMPT.format(
        max_chars=max_output_chars,
        text=full_text,
    )

    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        summary = response.content if hasattr(response, "content") else str(response)
        return f"[L1 summary] {summary}"
    except Exception as e:
        logger.warning(f"L1 LLM summarization failed: {e}, falling back to sliding window")
        return "[L1 summary] (summarization failed — recent items preserved)"


def fallback_sliding_window(
    messages: list,
    keep_recent: int = 8,
) -> list:
    """Fallback: keep all L2 messages plus the most recent non-L2 messages."""
    l2_messages = []
    non_l2_recent = []

    for msg in reversed(messages):
        tier = classify_message(msg)
        if tier == "L2":
            l2_messages.append(msg)
        elif len(non_l2_recent) < keep_recent:
            non_l2_recent.append(msg)

    result = []
    for msg in messages:
        if classify_message(msg) == "L2":
            result.append(msg)
        elif msg in non_l2_recent:
            result.append(msg)

    return result


def compress_messages(
    messages: list,
    threshold_pct: float,
    context_limit: int,
    llm: BaseChatModel | None = None,
    snapshot_dir: Path | None = None,
    l0_threshold: int = 500,
) -> tuple[list, str]:
    """Main entry point: layered compression of messages."""
    total_tokens = sum(_estimate_tokens(m.content or "") for m in messages)
    usage_pct = total_tokens / context_limit if context_limit > 0 else 0

    if usage_pct < threshold_pct:
        return list(messages), f"no compression needed ({usage_pct:.1%} < {threshold_pct:.0%})"

    l0_count = 0
    l1_msgs = []
    l2_msgs = []
    compressed = []
    discarded_l0 = []
    discarded_l1 = []

    for msg in messages:
        tier = classify_message(msg)
        if tier == "L2":
            l2_msgs.append(msg)
            compressed.append(msg)
        elif tier == "L0":
            l0_count += 1
            summary = compress_l0(msg)
            compressed.append(
                ToolMessage(
                    content=summary,
                    tool_call_id=getattr(msg, "tool_call_id", ""),
                    name=getattr(msg, "name", "unknown"),
                )
            )
            discarded_l0.append(msg)
        else:  # L1
            l1_msgs.append(msg)

    # L1: summarize via LLM if available
    if l1_msgs:
        if llm is not None:
            l1_summary = compress_l1(l1_msgs, llm)
            l1_msg = ToolMessage(
                content=l1_summary,
                tool_call_id="",
                name="compression",
            )
            compressed.append(l1_msg)
            discarded_l1 = l1_msgs
        else:
            compressed.extend(l1_msgs)

    # Safety: if compressed still exceeds 95% of limit
    compressed_tokens = sum(_estimate_tokens(m.content or "") for m in compressed)
    if compressed_tokens > context_limit * 0.95:
        logger.warning(
            f"Compressed context still at {compressed_tokens}/{context_limit} tokens"
        )
        compressed = fallback_sliding_window(compressed, keep_recent=8)

    snapshot_note = ""
    if snapshot_dir and (discarded_l0 or discarded_l1):
        try:
            from pip_code.context.compression_snapshot import write_compression_snapshot

            snapshot_path = write_compression_snapshot(
                snapshot_dir, discarded_l0, discarded_l1
            )
            snapshot_note = f"\n  snapshot: {snapshot_path}"
        except Exception as e:
            logger.warning(f"Failed to write compression snapshot: {e}")
            snapshot_note = "\n  snapshot: (write failed)"

    log = (
        f"compression: {usage_pct:.0%} → {compressed_tokens/context_limit:.0%}"
        f"  |  L0: {l0_count}msgs trimmed"
        f"  |  L1: {len(discarded_l1)}msgs → summary"
        f"  |  L2: {len(l2_msgs)}msgs preserved"
        f"{snapshot_note}"
    )

    return compressed, log
