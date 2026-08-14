from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.base import BaseCheckpointSaver
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from pip_code.agent.state import AgentState
from pip_code.agent.nodes import make_think_node, make_route_node, make_tools_node_with_hooks
from pip_code.config.model import AgentConfig
from pip_code.agent.delegation import DelegationPolicy


def create_agent_graph(
    llm: BaseChatModel,
    system_prompt: str,
    tools: list[BaseTool],
    checkpointer: BaseCheckpointSaver | None = None,
    max_iterations: int = 50,
    hook_mgr=None,
    agent_config: AgentConfig | None = None,
    perm_mgr=None,
    delegation_policy: DelegationPolicy | None = None,
    base_context_tokens: int = 0,
):
    workflow = StateGraph(AgentState)

    think = make_think_node(
        llm,
        system_prompt,
        tools if tools else None,
        agent_config,
        delegation_policy=delegation_policy,
        base_context_tokens=base_context_tokens,
    )

    workflow.add_node("think", think)
    if tools:
        tools_node = make_tools_node_with_hooks(
            tools, hook_mgr, perm_mgr, delegation_policy=delegation_policy
        )
        workflow.add_node("tools", tools_node)

    workflow.set_entry_point("think")

    if tools:
        workflow.add_conditional_edges(
            "think",
            lambda s: make_route_node(s, max_iterations=max_iterations),
            {"tools": "tools", "__end__": END},
        )
        workflow.add_edge("tools", "think")
    else:
        workflow.add_conditional_edges(
            "think",
            lambda s: make_route_node(s, max_iterations=max_iterations),
            {"__end__": END},
        )

    return workflow.compile(checkpointer=checkpointer)
