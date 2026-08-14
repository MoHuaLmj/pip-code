import pytest
from unittest.mock import MagicMock
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.prebuilt import ToolNode
from langgraph.graph import StateGraph
from pip_code.agent.state import AgentState
from pip_code.tools.context_status import context_status, make_context_status_tool


class TestContextStatus:
    def test_returns_percentage_and_level(self):
        msgs = [SystemMessage(content="x" * 100)] + [
            HumanMessage(content="x" * 1000),
            AIMessage(content="y" * 1000),
        ] * 10
        result = context_status(msgs, context_limit=80000)
        assert "%" in result
        assert "充裕" in result or "注意" in result or "紧张" in result or "危险" in result

    def test_high_usage_triggers_warning(self):
        msgs = [SystemMessage(content="x")] + [
            HumanMessage(content="z" * 8000),
            AIMessage(content="z" * 8000),
        ] * 10
        result = context_status(msgs, context_limit=50000)
        assert "危险" in result

    def test_tool_uses_injected_state_and_exposes_zero_arguments(self):
        status_tool = make_context_status_tool(context_limit=200000, base_tokens=100)
        schema = convert_to_openai_tool(status_tool)["function"]["parameters"]
        assert schema["properties"] == {}

        call = AIMessage(
            content="",
            tool_calls=[{"name": "context_status", "args": {}, "id": "status-1"}],
        )
        workflow = StateGraph(AgentState)
        workflow.add_node("tools", ToolNode([status_tool]))
        workflow.set_entry_point("tools")
        workflow.set_finish_point("tools")
        graph = workflow.compile()
        result = graph.invoke({
            "messages": [HumanMessage(content="hi"), call],
            "project_context": "",
            "iteration_count": 0,
            "sub_agent_results": {},
        })
        assert "Context:" in result["messages"][-1].content
        assert "%" in result["messages"][-1].content

    def test_empty_messages(self):
        result = context_status([], context_limit=200000)
        assert "0%" in result or "0.0%" in result
