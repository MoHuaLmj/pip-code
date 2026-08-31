"""End-to-end streaming verification outside pytest.

Builds a real LangGraph think->tools->think loop with a scripted streaming
BaseChatModel (tool_call_chunks preserved, unlike GenericFakeChatModel) and
drives the actual REPL consumer `_handle_user_input`.
"""
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, MessagesState, StateGraph

from pip_code.agent.nodes import _invoke_llm, make_tools_node_with_hooks
from pip_code.cli.repl import _handle_user_input
from pip_code.tools.file import read_file_tool


class ScriptedModel(BaseChatModel):
    script: list
    i: int = 0

    def _next(self):
        msg = self.script[self.i]
        self.i += 1
        return msg

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        msg = self._next()
        tcc = [
            {
                "name": tc["name"],
                "args": json.dumps(tc["args"]),
                "id": tc["id"],
                "type": "tool_call_chunk",
            }
            for tc in (msg.tool_calls or [])
        ]
        for part in msg.content.split(" "):
            yield ChatGenerationChunk(
                message=AIMessageChunk(content=part, tool_call_chunks=tcc)
            )

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return ChatResult(generations=[ChatGeneration(message=self._next())])

    @property
    def _llm_type(self):
        return "scripted"


def test_full_streaming_roundtrip():
    llm = ScriptedModel(
    script=[
        AIMessage(
            content="reading file",
            tool_calls=[
                {"name": "read_file", "args": {"file_path": "x"}, "id": "c1"}
            ],
        ),
        AIMessage(content="done streaming reply"),
    ]
    )

    workflow = StateGraph(MessagesState)
    workflow.add_node("think", lambda s, config: {"messages": [_invoke_llm(llm, s["messages"])]})
    workflow.add_node("tools", make_tools_node_with_hooks([read_file_tool]))
    workflow.set_entry_point("think")
    workflow.add_conditional_edges(
    "think", lambda s: "tools" if s["messages"][-1].tool_calls else END
    )
    workflow.add_edge("tools", "think")
    graph = workflow.compile(checkpointer=MemorySaver())

    console = MagicMock()
    hook_mgr = MagicMock()
    hook_mgr.run.return_value = SimpleNamespace(continue_=True, reason=None, context=None)
    _handle_user_input(
    "read x", MagicMock(), MagicMock(), hook_mgr, "t",
    {"configurable": {"thread_id": "t"}},
    {"messages": [], "project_context": "", "iteration_count": 0, "sub_agent_results": {}},
    console, graph,
    )

    tokens = " ".join(c.args[0] for c in console.stream_token.call_args_list if c.args[0])
    print("streamed tokens    :", repr(tokens))
    tr = console.print_tool_result.call_args_list[0].args
    print("tool result shown  :", tr[0], repr(tr[1][:30]), "| elapsed>=0:", tr[2] >= 0)
    print("end_stream called  :", console.end_stream.call_count)
    print("no dup response    :", console.print_response.call_count == 0)

    assert "reading file" in tokens and "done streaming reply" in tokens, tokens
    assert tr[0] == "read_file" and tr[2] >= 0
    assert console.end_stream.call_count >= 1
    assert console.print_response.call_count == 0
    print("\nE2E STREAMING: ALL CHECKS PASSED")

