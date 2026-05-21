import time
import logging
from pathlib import Path
from langchain_core.messages import SystemMessage, BaseMessage, ToolMessage
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from pip_code.agent.state import AgentState
from pip_code.config.model import AgentConfig

logger = logging.getLogger(__name__)


def _repair_messages(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Remove orphaned AIMessage tool_calls that lack matching ToolMessages.

    DeepSeek and some providers reject requests where an assistant message with
    tool_calls is not followed by a ToolMessage for each tool_call_id.
    """
    if not messages:
        return messages

    # Find all tool_call_ids that have a matching ToolMessage
    responded_ids: set[str] = set()
    for msg in messages:
        if isinstance(msg, ToolMessage):
            tc_id = getattr(msg, "tool_call_id", "")
            if tc_id:
                responded_ids.add(tc_id)

    repaired = []
    for msg in messages:
        if isinstance(msg, BaseMessage) and hasattr(msg, "tool_calls") and msg.tool_calls:
            # Check if ALL tool_call_ids in this AIMessage have responses
            tc_ids = {tc.get("id", "") for tc in msg.tool_calls if tc.get("id")}
            if tc_ids and not tc_ids.issubset(responded_ids):
                logger.warning(
                    f"Dropping orphaned tool_calls: {tc_ids - responded_ids}"
                )
                continue  # skip this orphaned AIMessage
        repaired.append(msg)

    return repaired


def _deny_pattern_from_args(tool_name: str, tool_args: dict) -> str:
    """Create a deny pattern from tool args. E.g., shell 'rm -rf build/' → 'rm *'"""
    if tool_name == "shell":
        parts = tool_args.get("command", "").split()
        if len(parts) <= 1:
            return f"{parts[0]} *" if parts else "*"
        return f"{parts[0]} *"
    elif tool_name in ("read_file", "write_file", "edit_file"):
        return tool_args.get("file_path", "*")
    return "*"


def make_think_node(
    llm: BaseChatModel,
    system_prompt: str,
    tools: list[BaseTool] | None = None,
    agent_config: AgentConfig | None = None,
):
    llm_with_tools = llm.bind_tools(tools) if tools else llm
    cfg = agent_config or AgentConfig()

    snapshot_dir = None
    if cfg.compress_snapshot_enabled:
        snapshot_dir = Path(".pip/compression_snapshots")

    def think(state: AgentState) -> dict:
        from pip_code.context.compression import (
            _estimate_tokens,
            compress_messages,
            auto_clean_l0,
        )

        full_prompt = f"{system_prompt}\nProject context: {state['project_context']}"
        messages = list(state["messages"])
        total_tokens = sum(_estimate_tokens(m.content or "") for m in messages)
        pct = total_tokens / cfg.context_limit if cfg.context_limit > 0 else 0

        if pct >= cfg.compress_aggressive_threshold:
            # Aggressive: full layered compression
            compressed, log = compress_messages(
                messages,
                threshold_pct=cfg.compress_aggressive_threshold,
                context_limit=cfg.context_limit,
                llm=llm,
                snapshot_dir=snapshot_dir,
                l0_threshold=cfg.l0_trim_threshold,
            )
            logger.info(log)
            compressed.insert(0, SystemMessage(content=full_prompt))
            compressed = _repair_messages(compressed)
            response = llm_with_tools.invoke(compressed)

        elif pct >= cfg.compress_conservative_threshold:
            # Conservative: L0 cleanup + warning
            cleaned = auto_clean_l0(messages, cfg.l0_trim_threshold)
            warning = (
                f"\n\n[system] Context at {pct:.0%}. "
                "Consider spawning sub-agents for tool-heavy work."
            )
            cleaned.insert(
                0,
                SystemMessage(content=full_prompt + warning),
            )
            cleaned = _repair_messages(cleaned)
            response = llm_with_tools.invoke(cleaned)

        else:
            # Normal mode
            full_messages = [SystemMessage(content=full_prompt), *messages]
            full_messages = _repair_messages(full_messages)
            response = llm_with_tools.invoke(full_messages)

        return {
            "messages": [response],
            "iteration_count": state["iteration_count"] + 1,
        }

    return think


def make_route_node(state: AgentState, max_iterations: int = 50) -> str:
    if state["iteration_count"] >= max_iterations:
        return "__end__"
    last_msg = state["messages"][-1]
    if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
        return "tools"
    return "__end__"


def make_tools_node_with_hooks(tools, hook_mgr=None, perm_mgr=None):
    from langgraph.prebuilt import ToolNode
    tool_node = ToolNode(tools)

    def execute_tools(state):
        last_msg = state["messages"][-1]
        has_tool_calls = hasattr(last_msg, "tool_calls") and last_msg.tool_calls

        if hook_mgr and has_tool_calls:
            for tc in last_msg.tool_calls:
                tool_name = tc.get("name", "unknown")
                tool_args = tc.get("args", {})

                result = hook_mgr.run("PreToolUse", {
                    "tool_name": tool_name,
                    "tool_args": tool_args,
                })
                if not result.continue_:
                    return {
                        "messages": [ToolMessage(
                            content=f"Hook blocked: {result.reason}",
                            tool_call_id=tc.get("id", ""),
                            name=tool_name,
                        )],
                    }

        # Permission check
        if perm_mgr is not None and has_tool_calls:
            for tc in last_msg.tool_calls:
                tool_name = tc.get("name", "unknown")
                tool_args = tc.get("args", {})

                if tool_name == "shell":
                    arg_summary = tool_args.get("command", "")
                elif tool_name in ("read_file", "write_file", "edit_file"):
                    arg_summary = tool_args.get("file_path", "")
                else:
                    arg_summary = str(tool_args)[:200]

                result = perm_mgr.check(tool_name, arg_summary)

                if result is not None:
                    if result.action == "deny":
                        return {
                            "messages": [ToolMessage(
                                content=f"Permission denied: {result.reason}",
                                tool_call_id=tc.get("id", ""),
                                name=tool_name,
                            )],
                        }
                    elif result.action == "ask":
                        from pip_code.cli.permissions_ui import confirm_dialog

                        danger = perm_mgr.classify_danger(tool_name, arg_summary)
                        choice = confirm_dialog(tool_name, arg_summary, danger)

                        if choice == "allow_once":
                            perm_mgr.mark_allow_once(tool_name, arg_summary)
                        elif choice == "allow_always_this":
                            perm_mgr.write_rule(tool_name, arg_summary, "allow")
                        elif choice == "allow_always_all":
                            perm_mgr.write_rule(tool_name, "*", "allow")
                        elif choice == "deny_always_this":
                            pattern = _deny_pattern_from_args(tool_name, tool_args)
                            perm_mgr.write_rule(tool_name, pattern, "deny")

                        if choice in ("deny_once", "deny_always_this"):
                            return {
                                "messages": [ToolMessage(
                                    content=f"Permission denied by user (choice: {choice})",
                                    tool_call_id=tc.get("id", ""),
                                    name=tool_name,
                                )],
                            }

        start_time = time.time()
        state_result = tool_node.invoke(state)
        elapsed = time.time() - start_time

        if hook_mgr:
            for msg in state_result.get("messages", []):
                hook_mgr.run("PostToolUse", {
                    "tool_name": getattr(msg, "name", "unknown"),
                    "tool_result": str(msg.content)[:500],
                    "tool_elapsed": round(elapsed, 2),
                })

        return state_result

    return execute_tools
