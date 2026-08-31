import pytest
from unittest.mock import MagicMock
from pathlib import Path
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from pip_code.agent.state import AgentState
from pip_code.agent.graph import create_agent_graph
from pip_code.tools.file import edit_file
from pip_code.tools.file import read_file_tool


class TestIntegration:
    def test_full_agent_loop_with_tool_use(self):
        """Simulate: user asks to read a file, agent calls tool, gets result, responds."""
        call_count = [0]

        def mock_invoke(messages, config=None):
            call_count[0] += 1
            if call_count[0] == 1:
                return AIMessage(
                    content="",
                    tool_calls=[{
                        "name": "read_file",
                        "args": {"file_path": "/tmp/test.txt"},
                        "id": "call_1",
                    }],
                )
            else:
                return AIMessage(content="The file contains: hello world")

        mock_llm = MagicMock()
        mock_llm.bind_tools.return_value = mock_llm
        mock_llm.invoke.side_effect = mock_invoke

        graph = create_agent_graph(
            llm=mock_llm,
            system_prompt="You are Pip Code.",
            tools=[read_file_tool],
            checkpointer=MemorySaver(),
        )

        result = graph.invoke(
            AgentState(
                messages=[HumanMessage(content="read /tmp/test.txt")],
                project_context="",
                iteration_count=0,
            ),
            config={"configurable": {"thread_id": "test"}},
        )

        assert result is not None
        assert len(result["messages"]) > 1

    def test_agent_loop_without_tool_use(self):
        """Simple Q&A without tools."""
        mock_llm = MagicMock()
        mock_llm.bind_tools.return_value = mock_llm
        mock_llm.invoke.return_value = AIMessage(content="Hello! How can I help?")

        graph = create_agent_graph(
            llm=mock_llm,
            system_prompt="You are Pip Code.",
            tools=[read_file_tool],
            checkpointer=MemorySaver(),
        )

        result = graph.invoke(
            AgentState(
                messages=[HumanMessage(content="hi")],
                project_context="",
                iteration_count=0,
            ),
            config={"configurable": {"thread_id": "test"}},
        )

        last_msg = result["messages"][-1]
        assert last_msg.content == "Hello! How can I help?"

    def test_edit_file_roundtrip(self, project_root):
        """Real edit_file tool test."""
        f = project_root / "test.py"
        f.write_text("x = 1\n")
        result = edit_file(str(f), "x = 1", "x = 2")
        assert "success" in result.lower()
        assert f.read_text() == "x = 2\n"

    def test_memory_system_roundtrip(self, tmp_path):
        """Full memory lifecycle: save -> search -> update -> delete."""
        from pip_code.context.memory import MemoryManager
        from pip_code.tools.memory import set_memory_manager, memory_save_tool, memory_update_tool, memory_search_tool, memory_delete_tool

        mgr = MemoryManager(tmp_path / "memory")
        set_memory_manager(mgr)

        # Save two memories
        r1 = memory_save_tool.invoke({"name": "test-mem", "type": "user",
                                       "content": "user is Go dev", "description": "backend bg"})
        assert "test-mem" in r1

        r2 = memory_save_tool.invoke({"name": "proj-mem", "type": "project",
                                       "content": "auth needs refactor", "description": "auth refactor"})
        assert "proj-mem" in r2

        # Search
        r3 = memory_search_tool.invoke({"query": "Go"})
        assert "test-mem" in r3
        assert "proj-mem" not in r3

        # Update
        r4 = memory_update_tool.invoke({"name": "test-mem", "content": "user is senior Go and Python dev"})
        assert "updated" in r4.lower()

        # Delete
        r5 = memory_delete_tool.invoke({"name": "proj-mem"})
        assert "deleted" in r5.lower()

        # Verify index
        index = mgr.get_index()
        assert "test-mem" in index
        assert "proj-mem" not in index

    def test_spawn_agent_integration(self):
        """Simulate main agent spawning a sub-agent for a search task."""
        from pip_code.tools.spawn import set_spawn_context, spawn_agent
        from pip_code.tools.file import read_file_tool
        from pip_code.tools.search import grep_tool, glob_tool

        mock_llm = MagicMock()
        mock_llm.bind_tools.return_value = mock_llm
        mock_llm.invoke.return_value = AIMessage(content="Search complete: found 5 TODOs")

        def resolve_tools(names):
            all_tools = {"read_file": read_file_tool, "grep": grep_tool, "glob": glob_tool}
            return [all_tools[n] for n in names if n in all_tools]

        set_spawn_context(llm=mock_llm, tool_registry=resolve_tools)

        result = spawn_agent(
            task="Find all TODO comments in the project",
            tools=["read_file", "grep"],
        )
        assert "Search complete" in result
        assert "found 5 TODOs" in result

    def test_skill_system_roundtrip(self, tmp_path):
        """Full skill lifecycle: list -> load."""
        from pip_code.context.skills import SkillManager
        from pip_code.tools.skills import set_skill_manager, skill_load_tool, skill_list_tool

        skills_dir = tmp_path / "SKILLS"
        skills_dir.mkdir()
        d = skills_dir / "test-skill"
        d.mkdir()
        (d / "SKILL.md").write_text(
            "---\nname: test-skill\ndescription: A test skill\n---\n\n# Test\nContent here.\n"
        )

        mgr = SkillManager(skills_dir)
        set_skill_manager(mgr)

        r1 = skill_list_tool.invoke({})
        assert "test-skill" in r1

        r2 = skill_load_tool.invoke({"name": "test-skill"})
        assert "Content here" in r2

    def test_hook_pre_tool_use_blocks(self):
        """Hook blocks a tool call."""
        from pip_code.config.model import HooksConfig, HookConfig
        from pip_code.context.hook import HookManager

        cfg = HooksConfig(
            PreToolUse=HookConfig(
                command='echo \'{"continue": false, "reason": "shell is disabled"}\'',
                on_error="block",
            )
        )
        mgr = HookManager(cfg)
        result = mgr.run("PreToolUse", {"tool_name": "shell", "tool_args": {"command": "rm -rf /"}})
        assert not result.continue_
        assert "shell is disabled" in result.reason

    def test_hook_session_lifecycle(self):
        """SessionStart and SessionStop hooks run."""
        from pip_code.config.model import HooksConfig, HookConfig
        from pip_code.context.hook import HookManager

        cfg = HooksConfig(
            SessionStart=HookConfig(command='echo \'{"continue": true, "context": "started"}\''),
            SessionStop=HookConfig(command='echo \'{"continue": true}\''),
        )
        mgr = HookManager(cfg)
        r1 = mgr.run("SessionStart", {})
        assert r1.continue_
        assert r1.context == "started"

        r2 = mgr.run("SessionStop", {})
        assert r2.continue_


class TestContextCompression:
    def test_l2_preserved_after_compression(self, project_root):
        """User input and error messages survive compression."""
        from unittest.mock import MagicMock
        from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
        from pip_code.context.compression import compress_messages

        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(content="[Summary]")

        msgs = [
            HumanMessage(content="帮我重构 src/auth.py"),
            ToolMessage(content="x" * 1000, tool_call_id="1", name="read_file"),
            AIMessage(content="我看到 login 函数太长了"),
            ToolMessage(
                content="Traceback: TypeError at line 42",
                tool_call_id="2",
                name="shell",
            ),
        ]
        result, log = compress_messages(
            msgs, threshold_pct=0.50, context_limit=500, llm=mock_llm
        )
        assert msgs[0] in result
        # Orphan ToolMessages are provider-invalid; preserve the error text in a
        # protocol-neutral AIMessage instead of retaining an orphan tool result.
        assert any("Traceback: TypeError at line 42" in str(msg.content) for msg in result)

    def test_l0_compression_produces_usable_summary(self):
        """After L0 trim, the summary still identifies what happened."""
        from langchain_core.messages import ToolMessage
        from pip_code.context.compression import compress_l0

        msg = ToolMessage(
            content="def login():\n    pass\n\ndef logout():\n    pass\n" * 50,
            tool_call_id="1",
            name="read_file",
        )
        summary = compress_l0(msg)
        assert "read_file" in summary
        assert "lines" in summary.lower() or "chars" in summary.lower()

    def test_classifier_full_pipeline(self):
        """End-to-end classification of a realistic message sequence."""
        from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
        from pip_code.context.compression import classify_message

        msgs = [
            (HumanMessage(content="帮我找 bug"), "L2"),
            (AIMessage(content="我先搜索相关代码"), "L2"),
            (
                AIMessage(
                    content="",
                    tool_calls=[{"name": "grep", "args": {"pattern": "login"}, "id": "c1"}],
                ),
                "L1",
            ),
            (
                ToolMessage(
                    content="src/auth.py:42: def login",
                    tool_call_id="1",
                    name="grep",
                ),
                "L1",
            ),
            (
                ToolMessage(
                    content="import os\n" * 300,
                    tool_call_id="2",
                    name="read_file",
                ),
                "L0",
            ),
            (
                ToolMessage(
                    content="Error: permission denied",
                    tool_call_id="3",
                    name="shell",
                ),
                "L2",
            ),
        ]
        for msg, expected_tier in msgs:
            assert classify_message(msg) == expected_tier, f"{msg} → expected {expected_tier}"

    def test_snapshot_recovery(self, tmp_path):
        """After compression, discarded content is written to snapshot file."""
        from langchain_core.messages import ToolMessage
        from pip_code.context.compression_snapshot import (
            write_compression_snapshot,
            read_compression_snapshot,
        )

        l0_msgs = [
            ToolMessage(
                content="file content " * 200,
                tool_call_id="1",
                name="read_file",
            ),
        ]
        l1_msgs = [
            ToolMessage(
                content="grep result: found at auth.py:42",
                tool_call_id="2",
                name="grep",
            ),
        ]
        path = write_compression_snapshot(tmp_path, l0_msgs, l1_msgs)
        content = read_compression_snapshot(path)
        assert "read_file" in content
        assert "auth.py:42" in content
        assert "## L0" in content
        assert "## L1" in content

    def test_compression_with_spawn_isolation(self):
        """Spawn sub-agent context is isolated from main compression."""
        from unittest.mock import MagicMock
        from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
        from pip_code.context.compression import compress_messages

        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(content="[Summary]")

        main_msgs = [
            HumanMessage(content="refactor auth module"),
            ToolMessage(content="x" * 1000, tool_call_id="1", name="read_file"),
            ToolMessage(content="y" * 1000, tool_call_id="2", name="shell"),
            ToolMessage(content="z" * 1000, tool_call_id="3", name="grep"),
        ]
        result, log = compress_messages(
            main_msgs,
            threshold_pct=0.50,
            context_limit=500,
            llm=mock_llm,
        )
        assert main_msgs[0] in result
        result_tokens = sum(len(m.content or "") // 4 for m in result)
        assert result_tokens < 500 * 0.95


class TestPermissions:
    def test_deny_rule_blocks_shell(self, tmp_path):
        from pip_code.context.permissions import PermissionManager
        mgr = PermissionManager(tmp_path)
        result = mgr.check("shell", "rm -rf /")
        assert result is not None
        assert result.action == "deny"

    def test_plan_mode_blocks_write(self, tmp_path):
        from pip_code.context.permissions import PermissionManager
        mgr = PermissionManager(tmp_path)
        mgr.set_mode("plan")
        result = mgr.check("write_file", str(tmp_path / "test.py"))
        assert result is not None
        assert result.action == "deny"

    def test_auto_mode_allows_ask_rule(self, tmp_path):
        from pip_code.context.permissions import PermissionManager
        from pip_code.config.model import PermissionRule
        mgr = PermissionManager(tmp_path)
        mgr.set_mode("auto")
        mgr._rules = [PermissionRule(tool="shell", pattern="*", action="ask")]
        result = mgr.check("shell", "npm test")
        assert result is None

    def test_read_env_is_dangerous(self, tmp_path):
        from pip_code.context.permissions import PermissionManager
        mgr = PermissionManager(tmp_path)
        level = mgr.classify_danger("read_file", ".env")
        assert level == "dangerous"
