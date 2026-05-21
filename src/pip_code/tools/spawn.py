from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from pip_code.agent.state import AgentState
from pip_code.agent.sub_agent import create_sub_agent_graph

# Module-level context, set by main.py
_spawn_llm = None
_tool_registry = None


def set_spawn_context(llm, tool_registry):
    global _spawn_llm, _tool_registry
    _spawn_llm = llm
    _tool_registry = tool_registry


DEFAULT_SUB_TOOLS = ["read_file", "grep", "glob"]


def spawn_agent(task: str, tools: list[str] | None = None, model: str | None = None) -> str:
    """Create a focused sub-agent to complete an independent subtask.
    The sub-agent has isolated context and returns a concise result.

    Args:
        task: One-sentence task description. E.g., "Search for all deprecated API calls".
        tools: List of tool names the sub-agent needs. Default: read_file, grep, glob.
        model: Model name for the sub-agent. Default: same as main agent.
    """
    if _spawn_llm is None:
        return "Error: spawn_agent not initialized (no LLM configured)"

    tool_names = tools if tools is not None else DEFAULT_SUB_TOOLS

    # Resolve tool objects from registry
    if _tool_registry is not None:
        resolved = _tool_registry(tool_names)
    else:
        resolved = []

    try:
        graph = create_sub_agent_graph(
            llm=_spawn_llm,
            task=task,
            tools=resolved,
            max_iterations=15,
        )
        initial_state = AgentState(
            messages=[HumanMessage(content=task)],
            project_context="",
            iteration_count=0,
        )
        result = graph.invoke(initial_state)
        last_msg = result["messages"][-1]
        output = last_msg.content if hasattr(last_msg, "content") and last_msg.content else "(no output)"
        iterations = result.get("iteration_count", "?")
        return f"[Sub-agent finished in {iterations} iterations]\n{output}"
    except Exception as e:
        return f"Error: sub-agent failed: {e}"


spawn_agent_tool = tool(spawn_agent)
