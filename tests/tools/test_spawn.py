import pytest
from unittest.mock import MagicMock
from langchain_core.messages import AIMessage
from pip_code.tools.spawn import spawn_agent, spawn_agent_tool, set_spawn_context


class TestSpawnAgent:
    def test_spawn_returns_result(self):
        mock_llm = MagicMock()
        mock_llm.bind_tools.return_value = mock_llm
        mock_llm.invoke.return_value = AIMessage(content="Found 3 deprecated APIs")

        set_spawn_context(llm=mock_llm, tool_registry=lambda names: [])

        result = spawn_agent(
            task="Search for deprecated API calls",
            tools=["read_file", "grep"],
        )
        assert "Found 3 deprecated APIs" in result

    def test_spawn_tool_invoke(self):
        mock_llm = MagicMock()
        mock_llm.bind_tools.return_value = mock_llm
        mock_llm.invoke.return_value = AIMessage(content="Result text")

        set_spawn_context(llm=mock_llm, tool_registry=lambda names: [])

        result = spawn_agent_tool.invoke({
            "task": "Search for TODOs",
            "tools": ["read_file", "grep"],
        })
        assert "Result text" in result

    def test_spawn_error_handling(self):
        mock_llm = MagicMock()
        mock_llm.bind_tools.return_value = mock_llm
        mock_llm.invoke.side_effect = RuntimeError("Model connection failed")

        set_spawn_context(llm=mock_llm, tool_registry=lambda names: [])

        result = spawn_agent(task="Search for TODOs")
        assert "Error" in result
