import asyncio
import logging
import os
import threading
from contextlib import suppress
from pathlib import Path
from langchain_core.tools import BaseTool, StructuredTool
from langchain_mcp_adapters.sessions import StdioConnection, create_session
from langchain_mcp_adapters.tools import load_mcp_tools
from pip_code.config.model import MCPServerConfig
from pip_code.sandbox.runner import SandboxRunner

logger = logging.getLogger(__name__)

# Suppress MCP server stderr noise (startup banners etc.)
_devnull = open(os.devnull, "w")
try:
    from mcp.client.stdio import stdio_client as _original_stdio_client
except ImportError:
    _original_stdio_client = None

if _original_stdio_client is not None:
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def _patched_stdio_client(*args, **kwargs):
        kwargs.setdefault("errlog", _devnull)
        async with _original_stdio_client(*args, **kwargs) as (read, write):
            yield read, write

    import mcp.client.stdio

    mcp.client.stdio.stdio_client = _patched_stdio_client

    # Also patch the reference in langchain_mcp_adapters (it used `from ... import`)
    with suppress(ImportError, AttributeError):
        import langchain_mcp_adapters.sessions

        langchain_mcp_adapters.sessions.stdio_client = _patched_stdio_client


def _augment_error(tool_name: str, error_msg: str) -> str:
    """Transform MCP tool errors into actionable guidance for the LLM."""
    lower = error_msg.lower()

    if "fetch" in tool_name or "fetchweb" in tool_name:
        if "no readable content" in lower:
            return (
                f"Could not fetch this page — it is likely JavaScript-rendered "
                f"and cannot be read via static HTTP.\n"
                f"→ Use web_search with keywords from this topic to find the information.\n"
                f"→ Or try a text-based alternative URL (e.g., a plain-text or Markdown page)."
            )
        if "header overflow" in lower or "maxcontentlength" in lower or "too large" in lower:
            return (
                f"Could not fetch this page — the response is too large.\n"
                f"→ Use web_search to find specific sections or summaries instead.\n"
                f"→ Or try fetching a smaller/specific sub-page."
            )
        if "parse error" in lower or "malformed" in lower:
            return (
                f"Could not fetch this page — the server returned a malformed response.\n"
                f"→ Try a different URL for the same information.\n"
                f"→ Or use web_search to find an alternative source."
            )

    if "search" in tool_name:
        if "no results" in lower or "totalresults" in lower:
            return (
                f"Search returned no useful results.\n"
                f"→ Try broader keywords or different search terms.\n"
                f"→ Try searching in a different language (e.g., English if Chinese failed, or vice versa).\n"
                f"→ Try using fewer keywords."
            )

    # Generic fallback: return the error with guidance
    return (
        f"Tool error: {error_msg}\n"
        f"→ This tool call failed. Try a different approach or use alternative tools."
    )


def _expand_env(env: dict[str, str]) -> dict[str, str]:
    """Expand ${VAR} references so secrets can stay in the environment."""
    return {key: os.path.expandvars(value) for key, value in env.items()}


class MCPManager:
    """Keeps one long-lived stdio session per server on a background event loop.

    Tool calls are bridged to that loop, so the MCP server process (e.g. npx)
    is started once at load time instead of on every invocation. A call that
    fails on the persistent session falls back to a fresh one-shot session.
    Servers are isolated: a dead server only costs its own tools.
    """

    def __init__(
        self,
        server_configs: list[MCPServerConfig],
        sandbox_runner: SandboxRunner | None = None,
        project_root: Path | None = None,
    ):
        self.configs = server_configs
        self.sandbox_runner = sandbox_runner
        self.project_root = project_root
        self._loop: asyncio.AbstractEventLoop | None = None
        self._session_cms: list = []

    def load_tools(self) -> list[BaseTool]:
        if not self.configs:
            return []

        connections: dict[str, StdioConnection] = {}
        timeouts: dict[str, int] = {}
        for cfg in self.configs:
            command = cfg.command
            args = list(cfg.args)
            env = _expand_env(cfg.env) or None
            if self.sandbox_runner is not None:
                wrapped = self.sandbox_runner.wrap_argv(
                    [command, *args],
                    cwd=self.project_root,
                    extra_env=env,
                )
                command = wrapped.argv[0]
                args = list(wrapped.argv[1:])
                env = wrapped.env
            connections[cfg.name] = StdioConnection(
                transport="stdio",
                command=command,
                args=args,
                env=env,
            )
            timeouts[cfg.name] = cfg.timeout

        self._loop = asyncio.new_event_loop()
        threading.Thread(
            target=self._loop.run_forever, daemon=True, name="pip-mcp"
        ).start()
        opened = self._run(self._open_all(connections, timeouts))

        tools: list[BaseTool] = []
        for name, connection, server_tools in opened:
            for t in server_tools:
                tools.append(self._wrap_tool(name, connection, t))
        return tools

    async def _open_all(self, connections: dict, timeouts: dict) -> list:
        opened = []
        for name, connection in connections.items():
            cm = None
            try:
                cm = create_session(connection)
                session = await cm.__aenter__()
                await asyncio.wait_for(session.initialize(), timeout=timeouts[name])
                server_tools = await asyncio.wait_for(
                    load_mcp_tools(session, server_name=name, tool_name_prefix=True),
                    timeout=timeouts[name],
                )
                self._session_cms.append(cm)
                opened.append((name, connection, server_tools))
            except Exception as e:
                logger.warning(
                    "MCP server '%s' unavailable, skipping its tools: %s", name, e
                )
                if cm is not None:
                    with suppress(Exception):
                        await cm.__aexit__(None, None, None)
        return opened

    def _run(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result()

    def _wrap_tool(self, name: str, connection, tool) -> BaseTool:
        async def _call_persistent_or_fresh(**kwargs):
            try:
                return await tool.ainvoke(kwargs)
            except Exception:
                # The persistent session died — retry once on a fresh session.
                fresh = await load_mcp_tools(
                    None,
                    connection=connection,
                    server_name=name,
                    tool_name_prefix=True,
                )
                match = next((t for t in fresh if t.name == tool.name), None)
                if match is None:
                    raise
                return await match.ainvoke(kwargs)

        def _run_sync(**kwargs):
            try:
                return self._run(_call_persistent_or_fresh(**kwargs))
            except Exception as e:
                return _augment_error(tool.name, str(e))

        wrapped = StructuredTool.from_function(
            func=_run_sync,
            name=tool.name,
            description=tool.description,
            args_schema=tool.args_schema,
            return_direct=False,
        )
        wrapped.metadata = getattr(tool, "metadata", None)
        return wrapped

    def close(self):
        """Shut down persistent sessions and the background loop."""
        if self._loop is None:
            return

        async def _close_all():
            for cm in reversed(self._session_cms):
                with suppress(Exception):
                    await cm.__aexit__(None, None, None)

        try:
            self._run(_close_all())
        except Exception as e:
            logger.warning("MCP shutdown error: %s", e)
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._loop = None
            self._session_cms = []
