from unittest.mock import AsyncMock, MagicMock, patch

from pip_code.config.model import MCPServerConfig
from pip_code.context.mcp import MCPManager
from pip_code.sandbox.runner import WrappedCommand


def test_mcp_server_command_is_wrapped_by_sandbox(project_root):
    runner = MagicMock()
    runner.wrap_argv.return_value = WrappedCommand(
        argv=("bwrap", "--", "npx", "server"),
        env={"PATH": "/usr/bin", "TOKEN": "explicit"},
    )
    client = MagicMock()
    client.get_tools = AsyncMock(return_value=[])

    with patch("pip_code.context.mcp.MultiServerMCPClient", return_value=client) as client_cls:
        tools = MCPManager(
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
        ).load_tools()

    assert tools == []
    runner.wrap_argv.assert_called_once_with(
        ["npx", "server"],
        cwd=project_root,
        extra_env={"TOKEN": "explicit"},
    )
    connections = client_cls.call_args.args[0]
    assert connections["test"]["command"] == "bwrap"
    assert connections["test"]["args"] == ["--", "npx", "server"]
    assert connections["test"]["env"]["TOKEN"] == "explicit"
