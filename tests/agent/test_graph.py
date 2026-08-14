import pytest
from unittest.mock import MagicMock
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.checkpoint.memory import MemorySaver
from pip_code.agent.state import AgentState
from pip_code.agent.graph import create_agent_graph
from pip_code.config.model import AgentConfig
from langchain_core.messages import ToolMessage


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

    def test_aggressive_compression_replaces_checkpoint_history(self, tmp_path):
        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = [
            AIMessage(content="compressed read"),
            AIMessage(content="done"),
        ]
        graph = create_agent_graph(
            llm=mock_llm,
            system_prompt="System",
            tools=[],
            checkpointer=MemorySaver(),
            agent_config=AgentConfig(
                context_limit=100,
                compress_conservative_threshold=0.1,
                compress_aggressive_threshold=0.1,
                compress_snapshot_enabled=False,
            ),
        )
        original_output = "x" * 1000
        state = AgentState(
            messages=[
                HumanMessage(content="inspect"),
                AIMessage(
                    content="",
                    tool_calls=[{"name": "read_file", "args": {}, "id": "c1"}],
                ),
                ToolMessage(content=original_output, tool_call_id="c1", name="read_file"),
            ],
            project_context=str(tmp_path),
            iteration_count=0,
            sub_agent_results={},
        )
        config = {"configurable": {"thread_id": "compressed-checkpoint"}}

        result = graph.invoke(state, config=config)
        persisted = graph.get_state(config).values["messages"]

        assert result["messages"] == persisted
        assert persisted[-1].content == "done"
        assert all(msg.content != original_output for msg in persisted)
