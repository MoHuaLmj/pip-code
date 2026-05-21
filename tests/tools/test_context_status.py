import pytest
from unittest.mock import MagicMock
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from pip_code.tools.context_status import context_status, context_status_tool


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

    def test_tool_invoke(self):
        result = context_status_tool.invoke({
            "messages": [HumanMessage(content="hi"), AIMessage(content="hello")],
            "context_limit": 200000,
        })
        assert "Context:" in result
        assert "%" in result

    def test_empty_messages(self):
        result = context_status([], context_limit=200000)
        assert "0%" in result or "0.0%" in result
