import pytest
from pathlib import Path
from unittest.mock import MagicMock

from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

from pip_code.cli.context_command import (
    get_context_stats,
    build_context_table,
    ContextStats,
)


class TestGetContextStats:
    def test_empty_messages(self):
        stats = get_context_stats([], 128000)
        assert stats.total_tokens == 0
        assert stats.context_limit == 128000
        assert stats.message_count == 0
        assert stats.usage_pct == 0.0

    def test_with_messages(self):
        msgs = [
            HumanMessage(content="hello world" * 10),
            AIMessage(content="response text" * 10),
        ]
        stats = get_context_stats(msgs, 128000)
        assert stats.total_tokens > 0
        assert stats.message_count == 2
        assert stats.usage_pct > 0

    def test_zero_context_limit(self):
        msgs = [HumanMessage(content="test")]
        stats = get_context_stats(msgs, 0)
        assert stats.usage_pct == 0.0


class TestBuildContextTable:
    def test_basic_table_structure(self):
        msgs = [
            HumanMessage(content="user input"),
            AIMessage(content="AI response"),
            ToolMessage(content="tool result", tool_call_id="1", name="grep"),
        ]

        mock_tool = MagicMock()
        mock_tool.name = "read_file"
        mock_tool.description = "Read a file from disk"
        mock_tool.args_schema = None

        table = build_context_table(
            system_prompt="You are Pip Code...",
            tools=[mock_tool],
            messages=msgs,
            context_limit=128000,
        )

        assert table is not None
        assert table.row_count > 0

    def test_table_contains_expected_sections(self):
        msgs = [HumanMessage(content="test")]
        mock_tool = MagicMock()
        mock_tool.name = "grep"
        mock_tool.description = "Search files"
        mock_tool.args_schema = None

        table = build_context_table(
            system_prompt="System prompt",
            tools=[mock_tool],
            messages=msgs,
            context_limit=128000,
        )

        # Extract text from first column cells
        cell_texts = []
        for cell in table.columns[0]._cells:
            if isinstance(cell, str):
                cell_texts.append(cell)
            elif hasattr(cell, 'plain'):
                cell_texts.append(cell.plain)
            else:
                cell_texts.append(str(cell))

        combined = " ".join(cell_texts)
        assert "System" in combined
        assert "Tool" in combined or "Definitions" in combined
        assert "Messages" in combined

    def test_with_memory_dir(self, tmp_path):
        memory_dir = tmp_path / "memory"
        memory_dir.mkdir()
        (memory_dir / "test.md").write_text(
            "---\nname: test\ndescription: test\nmetadata:\n  type: user\n---\nMemory content"
        )

        msgs = [HumanMessage(content="test")]
        mock_tool = MagicMock()
        mock_tool.name = "grep"
        mock_tool.description = "Search"
        mock_tool.args_schema = None

        table = build_context_table(
            system_prompt="System prompt",
            tools=[mock_tool],
            messages=msgs,
            memory_dir=memory_dir,
            context_limit=128000,
        )
        assert table is not None
        assert table.row_count > 0

    def test_with_snapshot_dir(self, tmp_path):
        snap_dir = tmp_path / "snapshots"
        snap_dir.mkdir()
        (snap_dir / "snap_001.md").write_text("Compressed content")

        msgs = [HumanMessage(content="test")]
        mock_tool = MagicMock()
        mock_tool.name = "grep"
        mock_tool.description = "Search"
        mock_tool.args_schema = None

        table = build_context_table(
            system_prompt="System prompt",
            tools=[mock_tool],
            messages=msgs,
            snapshot_dir=snap_dir,
            context_limit=128000,
        )
        assert table is not None
        assert table.row_count > 0

    def test_handles_none_content_messages(self):
        """Messages with None content should not crash."""
        msgs = [
            AIMessage(content="", tool_calls=[{"name": "grep", "args": {}, "id": "c1"}]),
            ToolMessage(content=None, tool_call_id="c1", name="grep"),
        ]
        mock_tool = MagicMock()
        mock_tool.name = "grep"
        mock_tool.description = "Search"
        mock_tool.args_schema = None

        table = build_context_table(
            system_prompt="System prompt",
            tools=[mock_tool],
            messages=msgs,
            context_limit=128000,
        )
        assert table is not None
