from langgraph.graph import StateGraph, END
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langchain_core.messages import SystemMessage, BaseMessage
from pip_code.agent.state import AgentState
from pip_code.agent.nodes import make_tools_node_with_hooks

SUB_AGENT_SYSTEM_PROMPT = """You are a focused sub-agent. Your ONLY job is to complete the task below.
- Do not ask questions. Do not explain what you're doing.
- Use the available tools to gather information.
- Return a concise result when done.
- If you cannot complete the task, return "SUB_AGENT_ERROR: reason".

Task: {task}"""


def _make_sub_agent_think(llm, system_prompt, tools):
    llm_with_tools = llm.bind_tools(tools) if tools else llm

    def think(state):
        messages: list[BaseMessage] = [
            SystemMessage(content=system_prompt),
            *state["messages"],
        ]
        response = llm_with_tools.invoke(messages)
        return {
            "messages": [response],
            "iteration_count": state.get("iteration_count", 0) + 1,
        }
    return think


def _make_sub_agent_route(has_tools=True, max_iterations=15):
    def route(state):
        if state.get("iteration_count", 0) >= max_iterations:
            return "__end__"
        if has_tools:
            last_msg = state["messages"][-1]
            if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
                return "tools"
        return "__end__"
    return route


def create_sub_agent_graph(
    llm: BaseChatModel,
    task: str,
    tools: list[BaseTool],
    max_iterations: int = 15,
    hook_mgr=None,
    perm_mgr=None,
):
    workflow = StateGraph(AgentState)
    system_prompt = SUB_AGENT_SYSTEM_PROMPT.format(task=task)

    think = _make_sub_agent_think(llm, system_prompt, tools if tools else None)

    workflow.add_node("think", think)
    if tools:
        workflow.add_node(
            "tools",
            make_tools_node_with_hooks(tools, hook_mgr=hook_mgr, perm_mgr=perm_mgr),
        )

    workflow.set_entry_point("think")

    route_fn = _make_sub_agent_route(has_tools=bool(tools), max_iterations=max_iterations)

    if tools:
        workflow.add_conditional_edges(
            "think",
            route_fn,
            {"tools": "tools", "__end__": END},
        )
        workflow.add_edge("tools", "think")
    else:
        workflow.add_conditional_edges(
            "think",
            route_fn,
            {"__end__": END},
        )

    return workflow.compile()
