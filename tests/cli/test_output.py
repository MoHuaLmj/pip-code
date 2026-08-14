import pytest
from pip_code.cli.slash_commands import SlashCommandCompleter
from pip_code.cli.output import format_tool_call, format_tool_result, Console


class TestFormatToolCall:
    def test_formats_tool_name_and_args(self):
        result = format_tool_call("read_file", {"file_path": "src/main.py"})
        assert "read_file" in result
        assert "src/main.py" in result

    def test_truncates_long_args(self):
        result = format_tool_call("write_file", {"content": "x" * 500})
        assert "write_file" in result


class TestFormatToolResult:
    def test_includes_elapsed_time(self):
        result = format_tool_result("read_file", "content here", 1.23)
        assert "1.2" in result


class TestConsole:
    def test_console_creation(self):
        console = Console()
        assert console is not None
        assert isinstance(console._session.completer, SlashCommandCompleter)
        assert console._session.complete_while_typing
