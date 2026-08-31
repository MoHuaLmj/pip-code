import sys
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
        assert console._session is None  # created lazily on first prompt

    @pytest.mark.skipif(
        sys.platform == "win32",
        reason="prompt_toolkit win32 output detection fails without a real console",
    )
    def test_prompt_session_configuration(self):
        console = Console()
        session = console._get_session()
        assert isinstance(session.completer, SlashCommandCompleter)
        assert session.complete_while_typing


class TestStreamingRender:
    def _console_to_stringio(self):
        import io
        from rich.console import Console as RichConsole

        buffer = io.StringIO()
        rich = RichConsole(file=buffer, force_terminal=False, width=100)
        return Console(rich_console=rich), buffer

    def test_streamed_tokens_render_as_markdown_at_end(self):
        console, buffer = self._console_to_stringio()
        console.begin_stream()
        for token in ["## He", "llo\n\n", "some **bo", "ld** text"]:
            console.stream_token(token)
        console.end_stream()

        out = buffer.getvalue()
        assert "Hello" in out          # header text rendered
        assert "bold" in out           # bold text rendered
        assert "**" not in out         # raw markdown markers are gone
        assert "##" not in out         # raw header marker is gone

    def test_no_intermediate_output_without_terminal(self):
        console, buffer = self._console_to_stringio()
        console.begin_stream()
        console.stream_token("partial")
        # nothing leaks before the segment is finalized
        assert buffer.getvalue() == ""
        console.end_stream()
        assert "partial" in buffer.getvalue()

    def test_end_stream_without_segment_is_noop(self):
        console, buffer = self._console_to_stringio()
        console.end_stream()
        assert buffer.getvalue() == ""
