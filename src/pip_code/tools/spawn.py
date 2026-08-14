from contextvars import ContextVar
from threading import BoundedSemaphore
from typing import Callable

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool

from pip_code.agent.state import AgentState
from pip_code.agent.sub_agent import create_sub_agent_graph
from pip_code.config.model import AgentConfig
from pip_code.context.model_registry import ModelProfile, ModelRegistry
from pip_code.context.token_count import count_message_tokens, count_messages_tokens

_spawn_llm = None
_tool_registry = None
_model_factory: Callable | None = None
_hook_mgr = None
_perm_mgr = None
_main_provider = "unknown"
_main_model = "main"
_main_profile = ModelRegistry().resolve(_main_provider, _main_model)
_agent_config = AgentConfig()
_spawn_slots = BoundedSemaphore(_agent_config.sub_agent_max_concurrency)
_spawn_depth: ContextVar[int] = ContextVar("pip_spawn_depth", default=0)

DEFAULT_SUB_TOOLS = ["read_file", "grep", "glob"]
FORBIDDEN_SUB_TOOLS = {"spawn_agent", "context_status"}


def set_spawn_context(
    llm,
    tool_registry,
    *,
    model_factory: Callable | None = None,
    main_provider: str = "unknown",
    main_model: str = "main",
    agent_config: AgentConfig | None = None,
    hook_mgr=None,
    perm_mgr=None,
):
    """Configure child execution dependencies once during application assembly."""
    global _spawn_llm, _tool_registry, _model_factory, _hook_mgr, _perm_mgr
    global _main_provider, _main_model, _main_profile, _agent_config, _spawn_slots
    _spawn_llm = llm
    _tool_registry = tool_registry
    _model_factory = model_factory
    _hook_mgr = hook_mgr
    _perm_mgr = perm_mgr
    _main_provider = main_provider
    _main_model = main_model
    _main_profile = ModelRegistry().resolve(main_provider, main_model)
    _agent_config = agent_config or AgentConfig()
    _spawn_slots = BoundedSemaphore(_agent_config.sub_agent_max_concurrency)


def _select_model(model: str | None):
    selected = model or _agent_config.sub_agent_model
    if not selected:
        return _spawn_llm, _main_profile, f"{_main_provider}:{_main_model}"
    if _model_factory is None:
        raise ValueError("model override requested but no model factory is configured")
    built = _model_factory(selected)
    if isinstance(built, tuple):
        llm, profile = built
    else:
        llm = built
        profile = ModelRegistry().resolve(_main_provider, selected)
    return llm, profile, f"{profile.provider}:{selected.split(':', 1)[-1]}"


def _usage_and_cost(messages: list, profile: ModelProfile) -> tuple[int, int, float | None]:
    input_tokens = 0
    output_tokens = 0
    has_usage = False
    for msg in messages:
        if not isinstance(msg, AIMessage):
            continue
        usage = getattr(msg, "usage_metadata", None) or {}
        if usage:
            has_usage = True
            input_tokens += int(usage.get("input_tokens", 0) or 0)
            output_tokens += int(usage.get("output_tokens", 0) or 0)
    if not has_usage:
        output_tokens = count_message_tokens(messages[-1]) if messages else 0
        input_tokens = max(count_messages_tokens(messages) - output_tokens, 0)
    return input_tokens, output_tokens, profile.estimate_cost(input_tokens, output_tokens)


def spawn_agent(task: str, tools: list[str] | None = None, model: str | None = None) -> str:
    """Run an isolated sub-agent with bounded tools, depth, concurrency, and cost reporting.

    Args:
        task: A self-contained one-sentence task.
        tools: Required tool names. Defaults to the configured read/search allowlist.
        model: Optional `provider:model` or bare model name override.
    """
    if _spawn_llm is None:
        return "Error: spawn_agent not initialized (no LLM configured)"

    depth = _spawn_depth.get()
    if depth >= _agent_config.sub_agent_max_depth:
        return f"Error: sub-agent depth limit reached ({_agent_config.sub_agent_max_depth})"

    requested = list(tools if tools is not None else DEFAULT_SUB_TOOLS)
    forbidden = sorted(set(requested) & FORBIDDEN_SUB_TOOLS)
    if forbidden:
        return f"Error: forbidden sub-agent tools requested: {', '.join(forbidden)}"
    allowed = set(_agent_config.sub_agent_allowed_tools)
    denied = sorted(set(requested) - allowed)
    if denied:
        return f"Error: tools outside sub-agent allowlist: {', '.join(denied)}"

    if not _spawn_slots.acquire(blocking=False):
        return (
            "Error: sub-agent concurrency limit reached "
            f"({_agent_config.sub_agent_max_concurrency})"
        )

    depth_token = _spawn_depth.set(depth + 1)
    try:
        sub_llm, profile, model_label = _select_model(model)
        resolved = _tool_registry(requested) if _tool_registry is not None else []
        resolved_names = {item.name for item in resolved}
        missing = sorted(set(requested) - resolved_names)
        if missing:
            return f"Error: requested tools are not registered: {', '.join(missing)}"

        graph = create_sub_agent_graph(
            llm=sub_llm,
            task=task,
            tools=resolved,
            max_iterations=_agent_config.sub_agent_max_iterations,
            hook_mgr=_hook_mgr,
            perm_mgr=_perm_mgr,
        )
        initial_state = AgentState(
            messages=[HumanMessage(content=task)],
            project_context="",
            iteration_count=0,
            sub_agent_results={},
        )
        result = graph.invoke(initial_state)
        messages = result["messages"]
        last_msg = messages[-1]
        output = last_msg.content if getattr(last_msg, "content", None) else "(no output)"
        output = str(output)
        if len(output) > _agent_config.sub_agent_result_max_chars:
            omitted = len(output) - _agent_config.sub_agent_result_max_chars
            output = output[: _agent_config.sub_agent_result_max_chars] + f"\n...[{omitted} chars omitted]"
        input_tokens, output_tokens, estimated_cost = _usage_and_cost(messages, profile)
        cost_text = "unknown" if estimated_cost is None else f"${estimated_cost:.6f}"
        iterations = result.get("iteration_count", "?")
        return (
            f"[Sub-agent finished in {iterations} iterations | model={model_label} | "
            f"tokens={input_tokens}in/{output_tokens}out | estimated_cost={cost_text}]\n"
            f"{output}"
        )
    except Exception as exc:
        return f"Error: sub-agent failed: {exc}"
    finally:
        _spawn_depth.reset(depth_token)
        _spawn_slots.release()


spawn_agent_tool = tool(spawn_agent)
