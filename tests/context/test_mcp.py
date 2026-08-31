from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from pip_code.config.model import MCPServerConfig
from pip_code.context.mcp import MCPManager
from pip_code.sandbox.runner import WrappedCommand


def _fake_tool(name: str):
    return SimpleNamespace(name=name, description="fake", args_schema=None)


def _fake_cm(session=None, error: Exception | None = None):
    cm = MagicMock()
    if error is not None:
        cm.__aenter__ = AsyncMock(side_effect=error)
    else:
        cm.__aenter__ = AsyncMock(return_value=session)
    cm.__aexit__ = AsyncMock(return_value=False)
    return cm


def test_mcp_server_command_is_wrapped_by_sandbox(project_root):
    runner = MagicMock()
    runner.wrap_argv.return_value = WrappedCommand(
        argv=("bwrap", "--", "npx", "server"),
        env={"PATH": "/usr/bin", "TOKEN": "explicit"},
    )
    session = MagicMock()
    session.initialize = AsyncMock()
    cm = _fake_cm(session)

    with patch("pip_code.context.mcp.create_session", return_value=cm) as create, \
         patch("pip_code.context.mcp.load_mcp_tools", new=AsyncMock(return_value=[])):
        manager = MCPManager(
            [
                MCPServerConfig(
                    name="test",
                    command="npx",
                    args=["server"],
                    env={"TOKEN": "explicit"},
                )
            ],
            sandbox_runner=runner,
            project_root=project_root,
        )
        try:
            tools = manager.load_tools()
        finally:
            manager.close()

    assert tools == []
    runner.wrap_argv.assert_called_once_with(
        ["npx", "server"],
        cwd=project_root,
        extra_env={"TOKEN": "explicit"},
    )
    connection = create.call_args.args[0]
    assert connection["command"] == "bwrap"
    assert connection["args"] == ["--", "npx", "server"]
    assert connection["env"]["TOKEN"] == "explicit"


def test_mcp_env_values_support_variable_expansion(project_root, monkeypatch):
    monkeypatch.setenv("PIP_MCP_TEST_TOKEN", "secret-value")
    runner = MagicMock()
    runner.wrap_argv.return_value = WrappedCommand(
        argv=("bwrap", "--", "npx", "server"),
        env={"PATH": "/usr/bin", "TOKEN": "secret-value"},
    )
    session = MagicMock()
    session.initialize = AsyncMock()
    cm = _fake_cm(session)

    with patch("pip_code.context.mcp.create_session", return_value=cm) as create, \
         patch("pip_code.context.mcp.load_mcp_tools", new=AsyncMock(return_value=[])):
        manager = MCPManager(
            [
                MCPServerConfig(
                    name="test",
                    command="npx",
                    args=["server"],
                    env={"TOKEN": "${PIP_MCP_TEST_TOKEN}"},
                )
            ],
            sandbox_runner=runner,
            project_root=project_root,
        )
        try:
            manager.load_tools()
        finally:
            manager.close()

    assert runner.wrap_argv.call_args.kwargs["extra_env"] == {"TOKEN": "secret-value"}
    connection = create.call_args.args[0]
    assert connection["env"]["TOKEN"] == "secret-value"


def test_dead_server_does_not_kill_other_servers_tools(project_root):
    session = MagicMock()
    session.initialize = AsyncMock()
    cms = {"web": _fake_cm(session), "broken": _fake_cm(error=RuntimeError("Connection closed"))}

    async def fake_load(session_arg, *, connection=None, server_name=None, tool_name_prefix=True):
        return [_fake_tool("web_search")]

    with patch("pip_code.context.mcp.create_session", side_effect=lambda conn: cms["broken"] if conn["command"] == "broken" else cms["web"]), \
         patch("pip_code.context.mcp.load_mcp_tools", new=fake_load):
        manager = MCPManager(
            [
                MCPServerConfig(name="web", command="npx", args=[]),
                MCPServerConfig(name="broken", command="broken", args=[]),
            ],
            project_root=project_root,
        )
        try:
            tools = manager.load_tools()
        finally:
            manager.close()

    assert [t.name for t in tools] == ["web_search"]


def test_dead_persistent_session_falls_back_to_fresh_session(project_root):
    session = MagicMock()
    session.initialize = AsyncMock()
    bound = MagicMock()
    bound.name = "web_search"
    bound.description = "fake"
    bound.args_schema = None
    bound.ainvoke = AsyncMock(side_effect=RuntimeError("session closed"))
    fresh = _fake_tool("web_search")
    fresh.ainvoke = AsyncMock(return_value="ok")

    async def fake_load(session_arg, *, connection=None, server_name=None, tool_name_prefix=True):
        if connection is not None:  # fresh one-shot session path
            return [fresh]
        return [bound]

    with patch("pip_code.context.mcp.create_session", return_value=_fake_cm(session)), \
         patch("pip_code.context.mcp.load_mcp_tools", new=fake_load):
        manager = MCPManager(
            [MCPServerConfig(name="web", command="npx", args=[])],
            project_root=project_root,
        )
        try:
            tools = manager.load_tools()
            result = tools[0].invoke({})
        finally:
            manager.close()

    assert result == "ok"
    bound.ainvoke.assert_awaited_once()
    fresh.ainvoke.assert_awaited_once()


def test_close_is_noop_before_load():
    MCPManager([]).close()


def test_mcp_server_timeout_defaults_to_30_seconds():
    cfg = MCPServerConfig(name="web", command="npx", args=[])
    assert cfg.timeout == 30
    cfg = MCPServerConfig(name="web", command="npx", args=[], timeout=5)
    assert cfg.timeout == 5
