import json
import logging
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    ToolMessage,
)
from langgraph.graph.message import REMOVE_ALL_MESSAGES

from pip_code.context.token_count import count_messages_tokens

L0_TOOL_NAMES = {"context_status", "task_list"}
ERROR_KEYWORDS = ("traceback", "error:", "exception", "failed")

logger = logging.getLogger(__name__)

L1_SUMMARIZE_PROMPT = """Summarize this tool activity concisely. The summary will replace the original tool-call blocks in the context window.

Requirements:
- Use first person ("I searched...", "I found...")
- Preserve ALL file paths and line numbers (e.g. src/auth.py:42)
- Preserve tool names, important arguments, numbers, and metrics
- Preserve the sequence of tool calls
- Drop code body details; record which files were read and what was learned
- Output MUST be under {max_chars} characters

Messages:
{text}
"""


def classify_message(msg: BaseMessage, l0_threshold: int = 500) -> str:
    """Classify a message as L0 (disposable), L1 (contextual), or L2 (critical)."""
    if isinstance(msg, HumanMessage):
        return "L2"

    if isinstance(msg, AIMessage):
        return "L1" if msg.tool_calls else "L2"

    if isinstance(msg, ToolMessage):
        content = msg.content or ""
        tool_name = getattr(msg, "name", "") or ""
        if isinstance(content, str) and any(
            keyword in content.lower() for keyword in ERROR_KEYWORDS
        ):
            return "L2"
        if tool_name in L0_TOOL_NAMES:
            return "L0"
        if isinstance(content, str) and len(content) > l0_threshold:
            return "L0"
        return "L1"

    return "L1"


# Kept as a compatibility alias for existing callers.
from pip_code.context.token_count import count_tokens as _estimate_tokens


def compress_l0(msg: ToolMessage) -> str:
    """Compress an L0 tool result to a short, protocol-compatible payload."""
    tool_name = getattr(msg, "name", "unknown")
    content = msg.content or ""
    if not isinstance(content, str):
        content = json.dumps(content, ensure_ascii=False, default=str)
    lines = content.split("\n") if content else []
    first_line = next((line.strip()[:80] for line in lines if line.strip()), "")
    return (
        f"[L0] {tool_name}: {len(lines)} lines, ~{len(content)} chars"
        + (f': "{first_line}..."' if first_line else "")
    )


def auto_clean_l0(messages: list, l0_threshold: int = 500) -> list:
    """Trim L0 ToolMessages while retaining their IDs and call ordering."""
    cleaned = []
    for msg in messages:
        if classify_message(msg, l0_threshold=l0_threshold) == "L0":
            cleaned.append(
                ToolMessage(
                    content=compress_l0(msg),
                    tool_call_id=getattr(msg, "tool_call_id", ""),
                    name=getattr(msg, "name", "unknown"),
                    id=getattr(msg, "id", None),
                )
            )
        else:
            cleaned.append(msg)
    return cleaned


def _serialize_message(msg: BaseMessage, max_content_chars: int = 4000) -> str:
    """Serialize tool metadata as well as content for faithful summarization."""
    if isinstance(msg, AIMessage) and msg.tool_calls:
        calls = [
            {
                "id": call.get("id", ""),
                "name": call.get("name", "unknown"),
                "args": call.get("args", {}),
            }
            for call in msg.tool_calls
        ]
        return f"AI tool calls: {json.dumps(calls, ensure_ascii=False, default=str)}"

    content = msg.content or ""
    if not isinstance(content, str):
        content = json.dumps(content, ensure_ascii=False, default=str)
    if len(content) > max_content_chars:
        half = max_content_chars // 2
        omitted = len(content) - max_content_chars
        content = f"{content[:half]}\n...[truncated {omitted} chars]...\n{content[-half:]}"
    if isinstance(msg, ToolMessage):
        return (
            f"Tool result name={getattr(msg, 'name', 'unknown')} "
            f"call_id={getattr(msg, 'tool_call_id', '')}:\n{content}"
        )
    return f"{type(msg).__name__}: {content}"


def compress_l1(
    messages: list,
    llm: BaseChatModel,
    max_output_chars: int = 3000,
) -> str:
    """Summarize a contiguous run of complete tool-call blocks."""
    if not messages:
        return ""
    full_text = "\n".join(
        f"[{index}] {_serialize_message(msg)}" for index, msg in enumerate(messages)
    )
    prompt = L1_SUMMARIZE_PROMPT.format(max_chars=max_output_chars, text=full_text)
    # Tagged so REPL token streaming can filter out internal summarization output
    response = llm.invoke(
        [HumanMessage(content=prompt)], config={"tags": ["pip-internal"]}
    )
    summary = response.content if hasattr(response, "content") else str(response)
    summary = str(summary)
    if len(summary) > max_output_chars:
        summary = summary[:max_output_chars] + "...[summary truncated]"
    return f"[L1 summary] {summary}"


def fallback_sliding_window(messages: list, keep_recent: int = 8) -> list:
    """Keep all L2 messages plus recent non-L2 messages."""
    recent_non_l2 = []
    for msg in reversed(messages):
        if classify_message(msg) != "L2" and len(recent_non_l2) < keep_recent:
            recent_non_l2.append(msg)
    return [
        msg
        for msg in messages
        if classify_message(msg) == "L2" or msg in recent_non_l2
    ]


def _split_protocol_blocks(messages: list[BaseMessage]) -> list[list[BaseMessage]]:
    """Group each assistant tool call with its matching results."""
    blocks: list[list[BaseMessage]] = []
    index = 0
    while index < len(messages):
        msg = messages[index]
        if isinstance(msg, AIMessage) and msg.tool_calls:
            expected = {call.get("id", "") for call in msg.tool_calls if call.get("id")}
            block = [msg]
            index += 1
            responded: set[str] = set()
            while index < len(messages) and isinstance(messages[index], ToolMessage):
                tool_msg = messages[index]
                call_id = getattr(tool_msg, "tool_call_id", "")
                if expected and call_id not in expected:
                    break
                block.append(tool_msg)
                responded.add(call_id)
                index += 1
                if expected and responded >= expected:
                    break
            blocks.append(block)
            continue
        blocks.append([msg])
        index += 1
    return blocks


def _is_critical_block(block: list[BaseMessage]) -> bool:
    if len(block) == 1 and not isinstance(block[0], ToolMessage):
        return classify_message(block[0]) == "L2"
    return any(
        classify_message(msg) == "L2" for msg in block if isinstance(msg, ToolMessage)
    )


def _deterministic_activity_summary(
    messages: list[BaseMessage], l0_threshold: int
) -> str:
    lines = []
    for msg in messages:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for call in msg.tool_calls:
                args = json.dumps(call.get("args", {}), ensure_ascii=False, default=str)
                lines.append(f"- called {call.get('name', 'unknown')} with {args}")
        elif isinstance(msg, ToolMessage):
            if classify_message(msg, l0_threshold=l0_threshold) == "L0":
                lines.append(f"  result: {compress_l0(msg)}")
            else:
                lines.append(f"  result: {_serialize_message(msg, max_content_chars=800)}")
    return "[Compressed tool activity]\n" + "\n".join(lines)


def replacement_messages(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Build an add_messages update that atomically replaces graph history."""
    return [RemoveMessage(id=REMOVE_ALL_MESSAGES), *messages]


def compress_messages(
    messages: list,
    threshold_pct: float,
    context_limit: int,
    llm: BaseChatModel | None = None,
    snapshot_dir: Path | None = None,
    l0_threshold: int = 500,
) -> tuple[list, str]:
    """Compress complete protocol blocks while preserving critical decisions."""
    total_tokens = count_messages_tokens(messages)
    usage_pct = total_tokens / context_limit if context_limit > 0 else 0
    if usage_pct < threshold_pct:
        return list(messages), f"no compression needed ({usage_pct:.1%} < {threshold_pct:.0%})"

    l0_count = 0
    l2_count = 0
    compressed: list[BaseMessage] = []
    discarded_l0: list[BaseMessage] = []
    discarded_l1: list[BaseMessage] = []
    pending_activity: list[BaseMessage] = []

    def flush_activity() -> None:
        nonlocal pending_activity
        if not pending_activity:
            return
        try:
            summary = (
                compress_l1(pending_activity, llm)
                if llm is not None
                else _deterministic_activity_summary(pending_activity, l0_threshold)
            )
            compressed.append(AIMessage(content=summary))
            discarded_l1.extend(pending_activity)
        except Exception as exc:
            logger.warning("L1 summarization failed; preserving recent protocol blocks: %s", exc)
            for recent_block in _split_protocol_blocks(pending_activity)[-8:]:
                compressed.extend(recent_block)
        pending_activity = []

    for block in _split_protocol_blocks(messages):
        if len(block) == 1 and isinstance(block[0], ToolMessage):
            flush_activity()
            orphan = block[0]
            if classify_message(orphan, l0_threshold) == "L0":
                recovered = compress_l0(orphan)
                l0_count += 1
                discarded_l0.append(orphan)
            else:
                recovered = _serialize_message(orphan, max_content_chars=1200)
            compressed.append(AIMessage(content=f"[Recovered tool result] {recovered}"))
            discarded_l1.append(orphan)
            continue

        if _is_critical_block(block):
            flush_activity()
            compressed.extend(block)
            l2_count += len(block)
            continue

        pending_activity.extend(block)
        for msg in block:
            if isinstance(msg, ToolMessage) and classify_message(msg, l0_threshold) == "L0":
                l0_count += 1
                discarded_l0.append(msg)
    flush_activity()

    compressed_tokens = count_messages_tokens(compressed)
    if compressed_tokens > context_limit * 0.95:
        logger.warning("Compressed context still at %s/%s tokens", compressed_tokens, context_limit)
        compressed = fallback_sliding_window(compressed, keep_recent=8)
        compressed_tokens = count_messages_tokens(compressed)

    snapshot_note = ""
    if snapshot_dir and (discarded_l0 or discarded_l1):
        try:
            from pip_code.context.compression_snapshot import write_compression_snapshot

            snapshot_path = write_compression_snapshot(
                snapshot_dir, discarded_l0, discarded_l1
            )
            snapshot_note = f"\n  snapshot: {snapshot_path}"
        except Exception as exc:
            logger.warning("Failed to write compression snapshot: %s", exc)
            snapshot_note = "\n  snapshot: (write failed)"

    log = (
        f"compression: {usage_pct:.0%} → {compressed_tokens/context_limit:.0%}"
        f"  |  L0: {l0_count}msgs trimmed"
        f"  |  L1: {len(discarded_l1)}msgs → summary"
        f"  |  L2: {l2_count}msgs preserved"
        f"{snapshot_note}"
    )
    return compressed, log
