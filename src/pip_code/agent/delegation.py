from dataclasses import dataclass
from enum import Enum

from langchain_core.messages import HumanMessage

from pip_code.tools.context_status import calculate_context_metrics


class DelegationAction(str, Enum):
    DIRECT = "DIRECT"
    PREFER = "PREFER_SPAWN"
    REQUIRE = "REQUIRE_SPAWN"


@dataclass(frozen=True)
class DelegationDecision:
    action: DelegationAction
    reason: str
    expected_tool_calls: int
    usage_pct: float

    def prompt_directive(self) -> str:
        return (
            "[Delegation Policy]\n"
            f"Decision: {self.action.value}\n"
            f"Reason: {self.reason}\n"
            f"Estimated tool calls: {self.expected_tool_calls}; "
            f"context usage: {self.usage_pct:.0f}%.\n"
            "When spawn is required, call spawn_agent instead of direct read/search tools."
        )


class DelegationPolicy:
    """Deterministic context- and scope-aware delegation policy."""

    DELEGABLE_TOOLS = {"read_file", "grep", "glob"}
    _SCOPE_MARKERS = (
        "all ", "entire ", "whole ", "every ", "across ", "project", "codebase",
        "architecture", "audit", "review", "compare", "所有", "全部", "整个",
        "全项目", "架构", "审查", "分析项目", "逐个", "分别",
    )
    _SEARCH_MARKERS = (
        "find", "search", "locate", "inspect", "analyze", "read", "查找", "搜索",
        "定位", "分析", "阅读", "梳理",
    )

    def __init__(
        self,
        context_limit: int = 128000,
        base_tokens: int = 0,
        prefer_threshold: float = 40.0,
        require_threshold: float = 60.0,
        critical_threshold: float = 80.0,
    ):
        self.context_limit = context_limit
        self.base_tokens = base_tokens
        self.prefer_threshold = prefer_threshold
        self.require_threshold = require_threshold
        self.critical_threshold = critical_threshold

    @staticmethod
    def _latest_task(messages: list) -> str:
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                return str(msg.content)
        return ""

    def estimate_tool_calls(self, task: str) -> int:
        text = task.lower()
        estimate = 1
        scope_hits = sum(marker in text for marker in self._SCOPE_MARKERS)
        search_hits = sum(marker in text for marker in self._SEARCH_MARKERS)
        if scope_hits:
            estimate += 2
        if scope_hits >= 2:
            estimate += 1
        if search_hits and scope_hits:
            estimate += 1
        if len(text) > 240:
            estimate += 1
        return min(estimate, 8)

    def evaluate(self, messages: list) -> DelegationDecision:
        metrics = calculate_context_metrics(
            messages, context_limit=self.context_limit, base_tokens=self.base_tokens
        )
        expected = self.estimate_tool_calls(self._latest_task(messages))
        if metrics.usage_pct >= self.critical_threshold:
            action = DelegationAction.REQUIRE
            reason = "context is in the critical pressure band"
        elif metrics.usage_pct >= self.require_threshold and expected >= 3:
            action = DelegationAction.REQUIRE
            reason = "high context pressure and multi-tool scope"
        elif metrics.usage_pct >= self.prefer_threshold or expected >= 3:
            action = DelegationAction.PREFER
            reason = "context pressure or task scope favors isolated execution"
        else:
            action = DelegationAction.DIRECT
            reason = "context is healthy and task scope is small"
        return DelegationDecision(action, reason, expected, metrics.usage_pct)

    def blocks_direct_calls(self, messages: list, tool_names: list[str]) -> bool:
        decision = self.evaluate(messages)
        if decision.action != DelegationAction.REQUIRE:
            return False
        if "spawn_agent" in tool_names:
            return False
        return any(name in self.DELEGABLE_TOOLS for name in tool_names)
