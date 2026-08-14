from langchain_core.messages import AIMessage, HumanMessage

from pip_code.agent.delegation import DelegationAction, DelegationPolicy
from pip_code.agent.nodes import make_tools_node_with_hooks
from langchain_core.tools import tool


@tool
def read_file(file_path: str) -> str:
    """Read a file."""
    return "content"


def test_small_task_with_healthy_context_stays_direct():
    policy = DelegationPolicy(context_limit=100000)
    decision = policy.evaluate([HumanMessage(content="Read README.md")])
    assert decision.action == DelegationAction.DIRECT


def test_repository_wide_analysis_prefers_spawn():
    policy = DelegationPolicy(context_limit=100000)
    decision = policy.evaluate(
        [HumanMessage(content="Analyze the entire project architecture and inspect all modules")]
    )
    assert decision.action == DelegationAction.PREFER
    assert decision.expected_tool_calls >= 3


def test_high_pressure_requires_spawn_and_blocks_direct_read():
    policy = DelegationPolicy(context_limit=100, base_tokens=90)
    messages = [
        HumanMessage(content="Inspect the project"),
        AIMessage(
            content="",
            tool_calls=[
                {"name": "read_file", "args": {"file_path": "README.md"}, "id": "c1"}
            ],
        ),
    ]
    decision = policy.evaluate(messages)
    assert decision.action == DelegationAction.REQUIRE

    node = make_tools_node_with_hooks([read_file], delegation_policy=policy)
    result = node({"messages": messages})
    assert "blocked" in result["messages"][0].content.lower()
