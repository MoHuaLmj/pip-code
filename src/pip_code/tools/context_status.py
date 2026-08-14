from dataclasses import dataclass
from typing import Annotated, Callable

from langchain_core.messages import BaseMessage
from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState

from pip_code.context.token_count import count_messages_tokens


@dataclass(frozen=True)
class ContextMetrics:
    total_tokens: int
    context_limit: int
    usage_pct: float
    recent_tokens: int
    recent_turns: int
    tokens_per_turn: int


def calculate_context_metrics(
    messages: list[BaseMessage],
    context_limit: int = 128000,
    base_tokens: int = 0,
) -> ContextMetrics:
    message_tokens = count_messages_tokens(messages)
    total = base_tokens + message_tokens
    pct = total / context_limit * 100 if context_limit > 0 else 0.0
    recent = messages[-10:]
    recent_tokens = count_messages_tokens(recent)
    turns = max(sum(1 for msg in recent if getattr(msg, "type", "") == "human"), 1)
    return ContextMetrics(
        total_tokens=total,
        context_limit=context_limit,
        usage_pct=pct,
        recent_tokens=recent_tokens,
        recent_turns=turns,
        tokens_per_turn=recent_tokens // turns,
    )


def context_status(
    messages: list[BaseMessage],
    context_limit: int = 128000,
    base_tokens: int = 0,
) -> str:
    """Format context pressure from real graph messages and fixed prompt overhead."""
    metrics = calculate_context_metrics(messages, context_limit, base_tokens)
    if metrics.usage_pct < 40:
        level = "充裕"
        recommendation = "Direct actions OK."
    elif metrics.usage_pct < 60:
        level = "注意"
        recommendation = "Consider spawn for tasks requiring >=3 tool calls."
    elif metrics.usage_pct < 80:
        level = "紧张"
        recommendation = "Prefer spawn for non-trivial work. Avoid large direct reads."
    else:
        level = "危险"
        recommendation = "Delegation policy requires spawn for delegable tool work."

    return (
        f"Context: {metrics.usage_pct:.0f}% used "
        f"(~{metrics.total_tokens}/{metrics.context_limit} tokens) - Level: {level}\n"
        f"Recent {metrics.recent_turns} turns: +{metrics.recent_tokens} tokens\n"
        f"Trend: +{metrics.tokens_per_turn} tokens/turn\n"
        f"Recommendation: {recommendation}"
    )


def make_context_status_tool(
    context_limit: int = 128000,
    base_tokens: int | Callable[[], int] = 0,
):
    """Create a zero-argument LLM tool whose messages are injected by ToolNode."""

    @tool("context_status")
    def _context_status_from_state(
        messages: Annotated[list[BaseMessage], InjectedState("messages")],
    ) -> str:
        """Report current context usage, growth trend, and delegation guidance."""
        fixed = base_tokens() if callable(base_tokens) else base_tokens
        return context_status(messages, context_limit=context_limit, base_tokens=fixed)

    return _context_status_from_state


# Backward-compatible default; main creates a configured instance.
context_status_tool = make_context_status_tool()
