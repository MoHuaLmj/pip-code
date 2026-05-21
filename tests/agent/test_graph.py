import pytest
from unittest.mock import MagicMock
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.checkpoint.memory import MemorySaver
from pip_code.agent.state import AgentState
from pip_code.agent.graph import create_agent_graph


class TestCreateAgentGraph:
    def test_graph_compiles_and_runs(self):
        mock_llm = MagicMock()
        mock_llm.bind_tools.return_value = mock_llm
        mock_llm.invoke.return_value = AIMessage(content="Hello!")

        graph = create_agent_graph(
            llm=mock_llm,
            system_prompt="You are a helpful assistant.",
            tools=[],
            checkpointer=MemorySaver(),
        )
        assert graph is not None

        result = graph.invoke(
            AgentState(
                messages=[HumanMessage(content="hi")],
                project_context="",
                iteration_count=0,
            ),
            config={"configurable": {"thread_id": "test-1"}},
        )
        assert result is not None
        assert "messages" in result
