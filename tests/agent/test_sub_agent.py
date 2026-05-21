import pytest
from unittest.mock import MagicMock
from langchain_core.messages import HumanMessage, AIMessage
from pip_code.agent.sub_agent import create_sub_agent_graph


class TestCreateSubAgentGraph:
    def test_graph_compiles_and_runs(self):
        mock_llm = MagicMock()
        mock_llm.bind_tools.return_value = mock_llm
        mock_llm.invoke.return_value = AIMessage(content="Task completed: found 3 matches")

        graph = create_sub_agent_graph(
            llm=mock_llm,
            task="Search for deprecated API calls",
            tools=[],
        )
        assert graph is not None

        result = graph.invoke({
            "messages": [HumanMessage(content="Search for deprecated API calls")],
            "project_context": "",
            "iteration_count": 0,
        })
        assert "messages" in result
        last_content = result["messages"][-1].content
        assert "Task completed" in last_content

    def test_respects_max_iterations(self):
        mock_llm = MagicMock()
        mock_llm.bind_tools.return_value = mock_llm
        mock_llm.invoke.return_value = AIMessage(
            content="",
            tool_calls=[{"name": "grep", "args": {"pattern": "test"}, "id": "1"}],
        )

        graph = create_sub_agent_graph(
            llm=mock_llm,
            task="Search endlessly",
            tools=[],
            max_iterations=3,
        )

        result = graph.invoke({
            "messages": [HumanMessage(content="Search")],
            "project_context": "",
            "iteration_count": 0,
        })
        assert result["iteration_count"] <= 3

    def test_sub_agent_system_prompt_contains_task(self):
        mock_llm = MagicMock()
        mock_llm.bind_tools.return_value = mock_llm
        mock_llm.invoke.return_value = AIMessage(content="Done")

        graph = create_sub_agent_graph(
            llm=mock_llm,
            task="Find all TODO comments",
            tools=[],
        )
        graph.invoke({
            "messages": [HumanMessage(content="Find all TODO comments")],
            "project_context": "",
            "iteration_count": 0,
        })

        call_args = mock_llm.invoke.call_args[0][0]
        system_msgs = [m for m in call_args if m.type == "system"]
        assert len(system_msgs) == 1
        assert "Find all TODO comments" in system_msgs[0].content
        assert "sub-agent" in system_msgs[0].content.lower()
