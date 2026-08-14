import asyncio
import logging
import os
from contextlib import suppress
from pathlib import Path
from langchain_core.tools import BaseTool, StructuredTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.sessions import StdioConnection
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


def _wrap_async_tool(tool: BaseTool) -> BaseTool:
    """Wrap an async-only MCP tool so it supports sync invocation.

    The wrapper retains the original tool's name, description, and args_schema.
    Each invocation creates a fresh asyncio event loop to run the MCP call.
    Error results are augmented with guidance to help the LLM self-correct.
    """

    async def _call_async(**kwargs):
        try:
            return await tool.ainvoke(kwargs)
        except Exception as e:
            msg = str(e)
            return _augment_error(tool.name, msg)

    def _run_sync(**kwargs):
        return asyncio.run(_call_async(**kwargs))

    wrapped = StructuredTool.from_function(
        func=_run_sync,
        name=tool.name,
        description=tool.description,
        args_schema=tool.args_schema,
        return_direct=False,
    )
    # Preserve the original tool's metadata
    wrapped.metadata = getattr(tool, "metadata", None)
    return wrapped


class MCPManager:
    def __init__(
        self,
        server_configs: list[MCPServerConfig],
        sandbox_runner: SandboxRunner | None = None,
        project_root: Path | None = None,
    ):
        self.configs = server_configs
        self.sandbox_runner = sandbox_runner
        self.project_root = project_root

    def load_tools(self) -> list[BaseTool]:
        """Connect to all configured MCP servers via MultiServerMCPClient.

        Each tool returned creates a fresh MCP session on every invocation,
        so there is no stale session problem.
        """
        if not self.configs:
            return []

        connections: dict[str, StdioConnection] = {}
        for cfg in self.configs:
            command = cfg.command
            args = list(cfg.args)
            env = cfg.env if cfg.env else None
            if self.sandbox_runner is not None:
                wrapped = self.sandbox_runner.wrap_argv(
                    [command, *args],
                    cwd=self.project_root,
                    extra_env=cfg.env,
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

        async def _load_all():
            client = MultiServerMCPClient(connections, tool_name_prefix=True)
            tools = await client.get_tools()
            return [_wrap_async_tool(t) for t in tools]

        try:
            return asyncio.run(_load_all())
        except Exception as e:
            logger.warning(f"MCP tool loading failed: {e}")
            return []
