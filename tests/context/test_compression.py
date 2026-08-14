import pytest
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from pip_code.context.compression import classify_message, compress_l0, auto_clean_l0


class TestClassifyMessage:
    def test_human_message_is_l2(self):
        msg = HumanMessage(content="帮我重构 src/auth.py")
        assert classify_message(msg) == "L2"

    def test_ai_text_response_is_l2(self):
        msg = AIMessage(content="我看到问题了，login 函数需要拆分")
        assert classify_message(msg) == "L2"

    def test_tool_error_is_l2(self):
        msg = ToolMessage(
            content="Traceback: TypeError: NoneType has no attribute 'id'",
            tool_call_id="1",
            name="shell",
        )
        assert classify_message(msg) == "L2"

    def test_tool_error_by_exit_code(self):
        msg = ToolMessage(
            content="Command failed with exit code 1",
            tool_call_id="1",
            name="shell",
        )
        assert classify_message(msg) == "L2"

    def test_ai_with_tool_calls_is_l1(self):
        msg = AIMessage(
            content="",
            tool_calls=[
                {"name": "read_file", "args": {"file_path": "src/auth.py"}, "id": "call_1"}
            ],
        )
        assert classify_message(msg) == "L1"

    def test_short_tool_success_is_l1(self):
        msg = ToolMessage(
            content="grep found 3 matches:\nsrc/auth.py:42: def login",
            tool_call_id="1",
            name="grep",
        )
        assert classify_message(msg) == "L1"

    def test_long_tool_success_is_l0(self):
        msg = ToolMessage(
            content="import os\n" * 200,  # > 500 chars
            tool_call_id="1",
            name="read_file",
        )
        assert classify_message(msg) == "L0"

    def test_status_query_tool_is_l0(self):
        msg = ToolMessage(
            content="Context: 45% used (~57600/128000 tokens)",
            tool_call_id="1",
            name="context_status",
        )
        assert classify_message(msg) == "L0"

    def test_unknown_message_type_defaults_to_l1(self):
        from langchain_core.messages import SystemMessage
        msg = SystemMessage(content="some system message")
        assert classify_message(msg) == "L1"


class TestCompressL0:
    def test_compress_long_tool_output(self):
        msg = ToolMessage(
            content="import os\nimport sys\n\ndef main():\n    pass\n" * 100,
            tool_call_id="1",
            name="read_file",
        )
        result = compress_l0(msg)
        assert "read_file" in result
        assert "L0" in result

    def test_compress_preserves_tool_name(self):
        msg = ToolMessage(
            content="x" * 600,
            tool_call_id="2",
            name="shell",
        )
        result = compress_l0(msg)
        assert "shell" in result


class TestAutoCleanL0:
    def test_cleans_only_l0_messages(self):
        from langchain_core.messages import HumanMessage, AIMessage
        msgs = [
            HumanMessage(content="user request"),
            ToolMessage(content="x" * 600, tool_call_id="1", name="read_file"),
            AIMessage(content="I found the issue"),
            ToolMessage(content="short output", tool_call_id="2", name="grep"),
        ]
        result = auto_clean_l0(msgs)
        assert len(result) == 4
        assert result[0] == msgs[0]  # HumanMessage unchanged
        assert result[2] == msgs[2]  # AIMessage text unchanged
        assert result[3] == msgs[3]  # short ToolMessage unchanged
        # The L0 message should be shortened
        assert len(result[1].content) < len(msgs[1].content)

    def test_empty_list_no_error(self):
        result = auto_clean_l0([])
        assert result == []

    def test_respects_configured_l0_threshold(self):
        msg = ToolMessage(content="x" * 100, tool_call_id="1", name="read_file")
        result = auto_clean_l0([msg], l0_threshold=50)
        assert result[0].content.startswith("[L0]")


from pip_code.context.compression import compress_l1, fallback_sliding_window


class TestCompressL1:
    def test_compress_l1_calls_llm_with_correct_prompt(self):
        from unittest.mock import MagicMock
        from langchain_core.messages import ToolMessage, AIMessage

        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(
            content="[Summary] I searched for 'login' and found 3 matches in auth.py"
        )

        msgs = [
            AIMessage(
                content="",
                tool_calls=[{"name": "grep", "args": {"pattern": "login"}, "id": "call_1"}],
            ),
            ToolMessage(
                content="src/auth.py:42: def login()\nsrc/auth.py:78: login(user)",
                tool_call_id="1",
                name="grep",
            ),
        ]
        result = compress_l1(msgs, mock_llm)
        assert "login" in result
        mock_llm.invoke.assert_called_once()
        # Verify the prompt asks for structured summary
        call_args = mock_llm.invoke.call_args[0][0]
        assert len(call_args) == 1  # one HumanMessage prompt
        prompt_text = call_args[0].content
        assert "file" in prompt_text.lower()
        assert "first person" in prompt_text.lower()

    def test_compress_l1_empty_list(self):
        from unittest.mock import MagicMock
        mock_llm = MagicMock()
        result = compress_l1([], mock_llm)
        assert result == ""


class TestFallbackSlidingWindow:
    def test_sliding_window_keeps_l2_and_recent_l1(self):
        from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

        msgs = [
            HumanMessage(content="initial request"),
            ToolMessage(content="result " * 50, tool_call_id="1", name="read_file"),
            AIMessage(content="analysis"),
            ToolMessage(content="result " * 50, tool_call_id="2", name="read_file"),
            ToolMessage(content="result " * 50, tool_call_id="3", name="shell"),
            AIMessage(content="final decision"),
        ]
        # L2: HumanMessage[0], AIMessage[2], AIMessage[5]
        # L0: ToolMessage[1], ToolMessage[3], ToolMessage[4] (all > 500 chars)
        result = fallback_sliding_window(msgs, keep_recent=2)
        # Should keep all L2 + recent 2 non-L2
        assert msgs[0] in result   # L2 HumanMessage
        assert msgs[2] in result   # L2 AIMessage
        assert msgs[5] in result   # L2 AIMessage


from pip_code.context.compression import compress_messages


class TestCompressMessages:
    def test_l2_preserved_after_compression(self):
        from unittest.mock import MagicMock
        from langchain_core.messages import HumanMessage, ToolMessage, AIMessage

        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(content="[Summary] did some work")

        msgs = [
            HumanMessage(content="帮我重构 src/auth.py"),
            AIMessage(content="", tool_calls=[{"name": "read_file", "args": {}, "id": "c1"}]),
            ToolMessage(content="x" * 600, tool_call_id="1", name="read_file"),
            AIMessage(content="我看到 login 函数太长了，需要拆分"),
            ToolMessage(content="y" * 600, tool_call_id="2", name="shell"),
        ]
        result, log = compress_messages(
            msgs,
            threshold_pct=0.01,
            context_limit=400,
            llm=mock_llm,
        )
        # L2 HumanMessage must be preserved verbatim
        assert msgs[0] in result
        # L2 AIMessage text must be preserved verbatim
        assert msgs[3] in result
        # Log should be non-empty
        assert "L0" in log

    def test_compression_reduces_tokens(self):
        from unittest.mock import MagicMock
        from langchain_core.messages import HumanMessage, ToolMessage, AIMessage

        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(content="[Summary]")

        msgs = [
            HumanMessage(content="short request"),
            ToolMessage(content="x" * 1000, tool_call_id="1", name="read_file"),
            ToolMessage(content="y" * 1000, tool_call_id="2", name="shell"),
        ]
        result, log = compress_messages(
            msgs,
            threshold_pct=0.50,
            context_limit=500,
            llm=mock_llm,
        )
        result_tokens = sum(len(m.content or "") // 4 for m in result)
        assert result_tokens < 500 * 0.95

    def test_no_compression_below_threshold(self):
        from langchain_core.messages import HumanMessage, ToolMessage

        msgs = [
            HumanMessage(content="hello"),
            ToolMessage(content="x" * 600, tool_call_id="1", name="shell"),
        ]
        result, log = compress_messages(
            msgs,
            threshold_pct=0.85,
            context_limit=128000,
        )
        assert len(result) == len(msgs)

    def test_aggressive_compression_never_leaves_orphan_tool_messages(self):
        from unittest.mock import MagicMock

        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(content="read src/auth.py and found login")
        msgs = [
            HumanMessage(content="inspect auth"),
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "read_file", "args": {"file_path": "src/auth.py"}, "id": "c1"}
                ],
            ),
            ToolMessage(content="x" * 1000, tool_call_id="c1", name="read_file"),
            AIMessage(content="login needs refactoring"),
        ]

        result, _ = compress_messages(msgs, 0.0, 1000, llm=mock_llm)

        assert not any(isinstance(msg, ToolMessage) for msg in result)
        assert result[0] == msgs[0]
        assert result[-1] == msgs[-1]
        prompt = mock_llm.invoke.call_args[0][0][0].content
        assert "read_file" in prompt
        assert "src/auth.py" in prompt

    def test_summary_failure_preserves_complete_protocol_block(self):
        from unittest.mock import MagicMock

        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = RuntimeError("summary unavailable")
        call = AIMessage(
            content="",
            tool_calls=[{"name": "grep", "args": {"pattern": "TODO"}, "id": "c1"}],
        )
        result_msg = ToolMessage(content="a.py:1 TODO", tool_call_id="c1", name="grep")

        result, _ = compress_messages(
            [HumanMessage(content="find TODOs"), call, result_msg],
            0.0,
            1000,
            llm=mock_llm,
        )

        assert call in result
        assert result_msg in result

    def test_replacement_update_really_removes_old_history(self):
        from langgraph.graph.message import add_messages
        from pip_code.context.compression import replacement_messages

        old = [HumanMessage(content="old"), AIMessage(content="old answer")]
        new = [HumanMessage(content="compressed"), AIMessage(content="new answer")]
        merged = add_messages(old, replacement_messages(new))
        assert [msg.content for msg in merged] == ["compressed", "new answer"]


class TestCompressionSnapshot:
    def test_write_and_read_snapshot(self, tmp_path):
        from langchain_core.messages import ToolMessage
        from pip_code.context.compression_snapshot import (
            write_compression_snapshot,
            read_compression_snapshot,
        )

        l0_msgs = [
            ToolMessage(content="long output " * 100, tool_call_id="1", name="read_file"),
        ]
        l1_msgs = [
            ToolMessage(content="grep result", tool_call_id="2", name="grep"),
        ]

        path = write_compression_snapshot(tmp_path, l0_msgs, l1_msgs)
        assert path.exists()
        content = read_compression_snapshot(path)
        assert "L0" in content
        assert "read_file" in content
        assert "L1" in content
        assert "grep" in content
