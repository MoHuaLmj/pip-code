import pytest
from unittest.mock import MagicMock
from langchain_core.messages import HumanMessage, AIMessage
from pip_code.agent.state import AgentState
from pip_code.agent.nodes import make_think_node, make_route_node


class TestThinkNode:
    def test_think_returns_state_with_ai_message(self):
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(content="I'll help with that")
        mock_llm.bind_tools.return_value = mock_llm

        think = make_think_node(mock_llm, system_prompt="You are Pip.")
        state = AgentState(
            messages=[HumanMessage(content="hello")],
            project_context="",
            iteration_count=0,
        )
        result = think(state)
        assert "messages" in result
        assert result["iteration_count"] == 1

    def test_think_includes_system_prompt(self):
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(content="ok")
        mock_llm.bind_tools.return_value = mock_llm

        think = make_think_node(mock_llm, system_prompt="Custom prompt")
        state = AgentState(
            messages=[HumanMessage(content="test")],
            project_context="/test",
            iteration_count=0,
        )
        think(state)
        call_args = mock_llm.invoke.call_args[0][0]
        system_msgs = [m for m in call_args if m.type == "system"]
        assert len(system_msgs) == 1
        assert "Custom prompt" in system_msgs[0].content
        assert "/test" in system_msgs[0].content


class TestRouteNode:
    def test_routes_to_tools_when_tool_calls_present(self):
        state = AgentState(
            messages=[
                HumanMessage(content="read foo.py"),
                AIMessage(
                    content="",
                    tool_calls=[{"name": "read_file", "args": {"file_path": "foo.py"}, "id": "1"}],
                ),
            ],
            project_context="",
            iteration_count=1,
        )
        result = make_route_node(state)
        assert result == "tools"

    def test_routes_to_end_when_no_tool_calls(self):
        state = AgentState(
            messages=[
                HumanMessage(content="hello"),
                AIMessage(content="Hi there!"),
            ],
            project_context="",
            iteration_count=1,
        )
        result = make_route_node(state)
        assert result == "__end__"

    def test_routes_to_end_when_max_iterations(self):
        msgs = [HumanMessage(content="x"), AIMessage(content="y")] * 30
        msgs[-1] = AIMessage(
            content="",
            tool_calls=[{"name": "read_file", "args": {"file_path": "x.py"}, "id": "1"}],
        )
        state = AgentState(
            messages=msgs,
            project_context="",
            iteration_count=51,
        )
        result = make_route_node(state, max_iterations=50)
        assert result == "__end__"
