from langchain_core.messages import HumanMessage, AIMessage
from pip_code.agent.state import AgentState


class TestAgentState:
    def test_state_creation(self):
        state = AgentState(
            messages=[HumanMessage(content="hello")],
            project_context="",
            iteration_count=0,
        )
        assert len(state["messages"]) == 1
        assert state["messages"][0].content == "hello"

    def test_iteration_count(self):
        state = AgentState(
            messages=[HumanMessage(content="test")],
            project_context="/home/project",
            iteration_count=7,
        )
        assert state["iteration_count"] == 7
        assert state["project_context"] == "/home/project"


class TestSystemPrompt:
    def test_prompt_is_non_empty(self):
        from pip_code.agent.prompt import build_system_prompt
        prompt = build_system_prompt()
        assert len(prompt) > 100
        assert "Pip Code" in prompt

    def test_prompt_includes_pip_md(self):
        from pip_code.agent.prompt import build_system_prompt
        prompt = build_system_prompt(pip_md_content="# Custom\nUse TDD")
        assert "Custom" in prompt
        assert "Use TDD" in prompt

    def test_prompt_includes_directory_tree(self):
        from pip_code.agent.prompt import build_system_prompt
        prompt = build_system_prompt(directory_tree="src/\n  main.py")
        assert "src/" in prompt
        assert "main.py" in prompt
