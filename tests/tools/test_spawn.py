import pytest
from unittest.mock import MagicMock
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from pip_code.config.model import AgentConfig
from pip_code.context.model_registry import ModelProfile
from pip_code.tools.spawn import spawn_agent, spawn_agent_tool, set_spawn_context


@tool
def read_file(file_path: str) -> str:
    """Read a test file."""
    return file_path


@tool
def grep(pattern: str) -> str:
    """Search test content."""
    return pattern


def resolve_tools(names):
    available = {"read_file": read_file, "grep": grep}
    return [available[name] for name in names if name in available]


class TestSpawnAgent:
    def test_spawn_returns_result(self):
        mock_llm = MagicMock()
        mock_llm.bind_tools.return_value = mock_llm
        mock_llm.invoke.return_value = AIMessage(content="Found 3 deprecated APIs")

        set_spawn_context(llm=mock_llm, tool_registry=resolve_tools)

        result = spawn_agent(
            task="Search for deprecated API calls",
            tools=["read_file", "grep"],
        )
        assert "Found 3 deprecated APIs" in result

    def test_spawn_tool_invoke(self):
        mock_llm = MagicMock()
        mock_llm.bind_tools.return_value = mock_llm
        mock_llm.invoke.return_value = AIMessage(content="Result text")

        set_spawn_context(llm=mock_llm, tool_registry=resolve_tools)

        result = spawn_agent_tool.invoke({
            "task": "Search for TODOs",
            "tools": ["read_file", "grep"],
        })
        assert "Result text" in result

    def test_spawn_error_handling(self):
        mock_llm = MagicMock()
        mock_llm.bind_tools.return_value = mock_llm
        mock_llm.invoke.side_effect = RuntimeError("Model connection failed")

        set_spawn_context(llm=mock_llm, tool_registry=resolve_tools)

        result = spawn_agent(task="Search for TODOs")
        assert "Error" in result

    def test_model_override_uses_factory_and_reports_cost(self):
        main_llm = MagicMock()
        cheap_llm = MagicMock()
        cheap_llm.bind_tools.return_value = cheap_llm
        cheap_llm.invoke.return_value = AIMessage(content="cheap result")
        factory = MagicMock(return_value=(
            cheap_llm,
            ModelProfile("openai", "gpt-5-mini", 400000, 0.25, 2.0, "economy"),
        ))
        set_spawn_context(
            llm=main_llm,
            tool_registry=resolve_tools,
            model_factory=factory,
            main_provider="openai",
            main_model="gpt-5",
        )

        result = spawn_agent("Search project", tools=["grep"], model="openai:gpt-5-mini")

        factory.assert_called_once_with("openai:gpt-5-mini")
        cheap_llm.invoke.assert_called_once()
        assert "model=openai:gpt-5-mini" in result
        assert "estimated_cost=$" in result

    def test_forbids_recursive_and_non_allowlisted_tools(self):
        mock_llm = MagicMock()
        set_spawn_context(llm=mock_llm, tool_registry=resolve_tools)
        assert "forbidden" in spawn_agent("recurse", tools=["spawn_agent"]).lower()
        assert "allowlist" in spawn_agent("execute", tools=["shell"]).lower()

    def test_concurrency_limit_is_enforced(self):
        import pip_code.tools.spawn as spawn_module

        mock_llm = MagicMock()
        set_spawn_context(
            llm=mock_llm,
            tool_registry=resolve_tools,
            agent_config=AgentConfig(sub_agent_max_concurrency=1),
        )
        assert spawn_module._spawn_slots.acquire(blocking=False)
        try:
            result = spawn_agent("Search project", tools=["grep"])
            assert "concurrency limit" in result
        finally:
            spawn_module._spawn_slots.release()
