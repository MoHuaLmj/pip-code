from types import SimpleNamespace
from unittest.mock import MagicMock

from langchain_core.messages import AIMessage, HumanMessage

from pip_code.cli.repl import _fork_session
from pip_code.session.manager import SessionManager


class _Snapshot:
    """Minimal stand-in for a LangGraph StateSnapshot."""

    def __init__(self, values):
        self.values = values


def test_fork_copies_messages_into_new_thread(tmp_path):
    sessions = SessionManager(tmp_path / "sessions")
    sessions.create_thread("original")  # becomes session #1

    graph = MagicMock()
    graph.get_state.return_value = _Snapshot(
        {"messages": [HumanMessage(content="hi"), AIMessage(content="done")]}
    )

    new_thread_id, new_config = _fork_session(
        graph, sessions, MagicMock(), MagicMock(), 1, MagicMock()
    )

    graph.update_state.assert_called_once()
    args, _kwargs = graph.update_state.call_args
    assert args[0] == new_config
    assert len(args[1]["messages"]) == 2

    forked = sessions.list_sessions()[0]
    assert forked["thread_id"] == new_thread_id
    assert forked["first_prompt"] == "(forked)"


def test_fork_without_messages_creates_empty_session(tmp_path):
    sessions = SessionManager(tmp_path / "sessions")
    sessions.create_thread("original")

    graph = MagicMock()
    graph.get_state.return_value = _Snapshot({})

    new_thread_id, _config = _fork_session(
        graph, sessions, MagicMock(), MagicMock(), 1, MagicMock()
    )

    graph.update_state.assert_not_called()
    assert sessions.get_thread_id_by_index(1) == new_thread_id


def test_fork_missing_session_reports_error(tmp_path):
    sessions = SessionManager(tmp_path / "sessions")
    graph = MagicMock()
    console = MagicMock()

    result = _fork_session(graph, sessions, MagicMock(), MagicMock(), 7, console)

    assert result == (None, None)
    console.print_error.assert_called_once()
    graph.update_state.assert_not_called()


class _FakeGraph:
    def __init__(self, events):
        self._events = events

    def stream(self, state, config, stream_mode=None):
        yield from self._events


class TestStreaming:
    def _run(self, events):
        from pip_code.cli.repl import _handle_user_input

        hook_mgr = MagicMock()
        hook_mgr.run.return_value = SimpleNamespace(continue_=True, reason=None, context=None)
        console = MagicMock()
        _handle_user_input(
            "hi", MagicMock(), MagicMock(), hook_mgr,
            "t1", {"configurable": {"thread_id": "t1"}},
            {"messages": [], "project_context": "", "iteration_count": 0, "sub_agent_results": {}},
            console, _FakeGraph(events),
        )
        return console

    @staticmethod
    def _chunk(text, tags=None):
        from langchain_core.messages import AIMessageChunk

        return ("messages", (AIMessageChunk(content=text), {"tags": tags, "langgraph_node": "think"}))

    def test_tokens_stream_live(self):
        from langchain_core.messages import AIMessage, ToolMessage

        console = self._run([
            self._chunk("Hel", tags=["pip-response"]),
            self._chunk("lo", tags=["pip-response"]),
            ("updates", {"think": {"messages": [AIMessage(content="Hello")]}}),
            ("updates", {"tools": {"messages": [
                ToolMessage(content="result", name="read_file", tool_call_id="1")
            ]}}),
        ])
        console.stream_token.assert_any_call("Hel")
        console.stream_token.assert_any_call("lo")
        console.end_stream.assert_called()
        console.print_response.assert_not_called()

    def test_untagged_and_internal_events_are_filtered(self):
        # Tool results, state-written messages (tags=None) and internal
        # summarization calls must not leak into the streamed response
        console = self._run([
            self._chunk("tool noise", tags=None),
            self._chunk("summary noise", tags=["pip-internal"]),
        ])
        console.stream_token.assert_not_called()

    def test_fallback_prints_full_response_when_no_tokens(self):
        from langchain_core.messages import AIMessage

        console = self._run([
            ("updates", {"think": {"messages": [AIMessage(content="Full reply")]}}),
        ])
        console.print_response.assert_called_once_with("Full reply")
        console.stream_token.assert_not_called()
