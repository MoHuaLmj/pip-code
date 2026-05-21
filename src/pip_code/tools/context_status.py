from langchain_core.messages import BaseMessage
from langchain_core.tools import tool


from pip_code.context.token_count import count_tokens as _estimate_tokens


def context_status(messages: list[BaseMessage], context_limit: int = 128000) -> str:
    """Monitor token usage with percentage thresholds and trend tracking.

    Args:
        messages: The conversation messages to analyze.
        context_limit: Maximum token limit for the context window.
    """
    total = sum(_estimate_tokens(m.content) for m in messages if m.content)
    pct = total / context_limit * 100 if context_limit > 0 else 0

    if pct < 40:
        level = "充裕"
        rec = "Direct actions OK."
    elif pct < 60:
        level = "注意"
        rec = "Consider spawn for tasks requiring >=3 tool calls."
    elif pct < 80:
        level = "紧张"
        rec = "Prefer spawn for non-trivial work. Avoid reading large files directly."
    else:
        level = "危险"
        rec = "Spawn sub-agents for all tool-using work. Consider context compression."

    # Recent trend (last 10 messages)
    recent = messages[-10:] if len(messages) >= 10 else messages
    recent_tokens = sum(_estimate_tokens(m.content) for m in recent if m.content)
    turns = max(len(recent) // 2, 1)
    rate = recent_tokens // turns

    return (
        f"Context: {pct:.0f}% used (~{total}/{context_limit} tokens) - Level: {level}\n"
        f"Recent {turns} turns: +{recent_tokens} tokens\n"
        f"Trend: +{rate} tokens/turn\n"
        f"Recommendation: {rec}"
    )


context_status_tool = tool(context_status)
