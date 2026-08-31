import pytest
from unittest.mock import MagicMock
from langchain_core.messages import HumanMessage, AIMessage
from pip_code.agent.state import AgentState
from pip_code.agent.nodes import make_think_node, make_route_node
from pip_code.config.model import AgentConfig
from langchain_core.messages import ToolMessage, RemoveMessage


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

    def test_aggressive_compression_returns_state_replacement(self, tmp_path):
        mock_llm = MagicMock()
        mock_llm.bind_tools.return_value = mock_llm
        mock_llm.invoke.side_effect = [
            AIMessage(content="compressed activity"),
            AIMessage(content="final"),
        ]
        think = make_think_node(
            mock_llm,
            system_prompt="System",
            agent_config=AgentConfig(
                context_limit=100,
                compress_aggressive_threshold=0.1,
                compress_conservative_threshold=0.1,
                compress_snapshot_enabled=False,
            ),
        )
        state = AgentState(
            messages=[
                HumanMessage(content="inspect"),
                AIMessage(
                    content="",
                    tool_calls=[{"name": "read_file", "args": {}, "id": "c1"}],
                ),
                ToolMessage(content="x" * 1000, tool_call_id="c1", name="read_file"),
            ],
            project_context=str(tmp_path),
            iteration_count=0,
            sub_agent_results={},
        )

        update = think(state)

        assert isinstance(update["messages"][0], RemoveMessage)
        assert update["messages"][-1].content == "final"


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


class TestPreviewEditDiff:
    def test_edit_file_diff_shows_replacement(self, tmp_path):
        from pip_code.agent.nodes import _preview_edit_diff

        target = tmp_path / "src.py"
        target.write_text("def hello():\n    pass\n")
        diff = _preview_edit_diff(
            "edit_file",
            {"file_path": str(target), "old_string": "pass", "new_string": "return 1"},
        )
        assert diff is not None
        assert "-    pass" in diff
        assert "+    return 1" in diff
        assert f"a/{target}" in diff

    def test_write_file_diff_against_existing_content(self, tmp_path):
        from pip_code.agent.nodes import _preview_edit_diff

        target = tmp_path / "src.py"
        target.write_text("old line\n")
        diff = _preview_edit_diff(
            "write_file", {"file_path": str(target), "content": "new line\n"}
        )
        assert diff is not None
        assert "-old line" in diff
        assert "+new line" in diff

    def test_new_file_shows_additions(self, tmp_path):
        from pip_code.agent.nodes import _preview_edit_diff

        target = tmp_path / "new.py"
        diff = _preview_edit_diff(
            "write_file", {"file_path": str(target), "content": "fresh\n"}
        )
        assert diff is not None
        assert "+fresh" in diff

    def test_non_write_tools_return_none(self):
        from pip_code.agent.nodes import _preview_edit_diff

        assert _preview_edit_diff("shell", {"command": "ls"}) is None

    def test_stale_old_string_returns_none(self, tmp_path):
        from pip_code.agent.nodes import _preview_edit_diff

        target = tmp_path / "src.py"
        target.write_text("content\n")
        assert _preview_edit_diff(
            "edit_file",
            {"file_path": str(target), "old_string": "absent", "new_string": "x"},
        ) is None


class TestInvokeLlmStreaming:
    def test_merges_streamed_chunks(self):
        from langchain_core.messages import AIMessageChunk
        from pip_code.agent.nodes import _invoke_llm

        llm = MagicMock()
        llm.stream.return_value = iter(
            [AIMessageChunk(content="Hel"), AIMessageChunk(content="lo")]
        )
        result = _invoke_llm(llm, [])
        assert result.content == "Hello"
        llm.invoke.assert_not_called()

    def test_falls_back_to_invoke_without_chunks(self):
        from pip_code.agent.nodes import _invoke_llm

        llm = MagicMock()
        llm.stream.return_value = iter([])
        llm.invoke.return_value = AIMessage(content="fallback")
        result = _invoke_llm(llm, [])
        assert result.content == "fallback"
        llm.invoke.assert_called_once()

    def test_think_uses_streaming_path(self):
        from langchain_core.messages import AIMessageChunk

        mock_llm = MagicMock()
        mock_llm.bind_tools.return_value = mock_llm
        mock_llm.stream.return_value = iter(
            [AIMessageChunk(content="streamed reply")]
        )

        think = make_think_node(mock_llm, system_prompt="You are Pip.")
        state = AgentState(
            messages=[HumanMessage(content="hello")],
            project_context="",
            iteration_count=0,
        )
        result = think(state)
        assert result["messages"][-1].content == "streamed reply"
        mock_llm.invoke.assert_not_called()
