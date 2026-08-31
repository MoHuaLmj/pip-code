from rich.console import Console as RichConsole
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.markdown import Markdown
from rich.rule import Rule
from rich.theme import Theme
from rich import box
from prompt_toolkit import PromptSession
from prompt_toolkit.shortcuts import CompleteStyle
from prompt_toolkit.history import InMemoryHistory
from pip_code.cli.slash_commands import SLASH_COMMANDS, SlashCommandCompleter

pip_theme = Theme({
    "tool.name": "bold cyan",
    "tool.args": "dim italic",
    "tool.time": "dim",
    "file.path": "underline bright_blue",
    "warning": "yellow",
    "error": "bold red",
    "success": "bold green",
    "prompt": "bold magenta",
    "dimmed": "dim",
    "highlight": "bold white",
    "muted": "rgb(128,128,128)",
    "accent": "rgb(130,170,255)",
})


class Console:
    def __init__(self, rich_console=None):
        self._console = rich_console or RichConsole(theme=pip_theme)
        self._live = None
        self._stream_buffer: list[str] | None = None
        self._session = None  # created lazily: PromptSession needs a real tty

    def _get_session(self):
        if self._session is None:
            self._session = PromptSession(
                history=InMemoryHistory(),
                completer=SlashCommandCompleter(),
                complete_while_typing=True,
            )
        return self._session

    # ── basic output ──────────────────────────────────────────────

    def print(self, *args, **kwargs):
        self._console.print(*args, **kwargs)

    def rule(self, title: str = ""):
        self._console.print(Rule(title, style="muted"))

    # ── welcome ───────────────────────────────────────────────────

    def print_welcome(self, project_root: str):
        logo = """\
  ┌──────────────────────────────────┐
  │  ██████╗ ██╗██████╗              │
  │  ██╔══██╗██║██╔══██╗             │
  │  ██████╔╝██║██████╔╝             │
  │  ██╔═══╝ ██║██╔═══╝              │
  │  ██║     ██║██║                  │
  │  ╚═╝     ╚═╝╚═╝                  │
  │  ██████╗ ██████╗ ██████╗ ███████╗│
  │  ██╔════╝██╔═══██╗██╔══██╗██╔════╝│
  │  ██║     ██║   ██║██║  ██║█████╗  │
  │  ██║     ██║   ██║██║  ██║██╔══╝  │
  │  ╚██████╗╚██████╔╝██████╔╝███████╗│
  │   ╚═════╝ ╚═════╝ ╚═════╝ ╚══════╝│
  └──────────────────────────────────┘"""
        self._console.print()
        self._console.print(logo, style="rgb(130,170,255)")
        self._console.print("  [dimmed]interactive coding agent[/dimmed]")
        self._console.print()
        self._console.print(f"  [muted]Project:[/muted] {project_root}")
        self._console.print("  [muted]Type[/muted] [prompt]/help[/prompt] [muted]for commands,[/muted] [prompt]/quit[/prompt] [muted]to exit.[/muted]")
        self._console.print()

    # ── tool display ──────────────────────────────────────────────

    def print_tool_call(self, tool_name: str, tool_args: dict):
        text = format_tool_call(tool_name, tool_args)
        self._console.print(text)

    def print_tool_result(self, tool_name: str, result: str, elapsed: float):
        text = format_tool_result(tool_name, result, elapsed)
        self._console.print(text)

    # ── LLM response ──────────────────────────────────────────────

    def print_response(self, content: str):
        """Render LLM response with Markdown support."""
        self._console.print(Markdown(content))

    # ── streaming ───────────────────────────────────────────────

    def begin_stream(self):
        """Open a live-rendered streaming segment (terminals only)."""
        self._stream_buffer = []
        self._live = None
        if self._console.is_terminal:
            from rich.live import Live

            self._live = Live(
                console=self._console,
                refresh_per_second=8,
                vertical_overflow="visible",
            )
            self._live.start()

    def stream_token(self, text: str):
        """Append a streaming LLM token; Markdown is rendered live."""
        if self._stream_buffer is None:
            self.begin_stream()
        self._stream_buffer.append(text)
        if self._live is not None:
            self._live.update(Markdown("".join(self._stream_buffer)))

    def end_stream(self):
        """Finalize the segment: leave the rendered Markdown on screen."""
        if self._stream_buffer is None:
            return
        if self._live is not None:
            self._live.stop()
            self._live = None
        else:
            self._console.print(Markdown("".join(self._stream_buffer)))
        self._stream_buffer = None

    # ── messages ──────────────────────────────────────────────────

    def print_warning(self, message: str):
        self._console.print(f"  [warning]⚠ {message}[/warning]")

    def print_error(self, message: str):
        self._console.print(f"  [error]✗ {message}[/error]")

    def print_success(self, message: str):
        self._console.print(f"  [success]✓ {message}[/success]")

    def print_info(self, message: str):
        self._console.print(f"  [dimmed]{message}[/dimmed]")

    # ── help ──────────────────────────────────────────────────────

    def print_help(self):
        table = Table(box=box.SIMPLE, border_style="muted", pad_edge=False)
        table.add_column("Command", style="prompt", no_wrap=True)
        table.add_column("Description", style="dimmed")
        for command in SLASH_COMMANDS:
            table.add_row(command.display, command.description)
        self._console.print(table)

    # ── sessions ──────────────────────────────────────────────────

    def print_sessions(self, lines: str):
        if not lines or lines == "(no past sessions)":
            self.print_info("No past sessions.")
            return
        self._console.print(lines)

    # ── compression ───────────────────────────────────────────────

    def print_compression(self, before_pct: float, after_pct: float, detail: str):
        text = Text()
        text.append("  ✓ Compressed: ", style="success")
        text.append(f"{before_pct:.0f}%", style="warning")
        text.append(" → ", style="dimmed")
        text.append(f"{after_pct:.0f}%", style="success")
        text.append(f"  {detail}", style="dimmed")
        self._console.print(text)

    # ── prompt ────────────────────────────────────────────────────

    def prompt(self, message: str = "", stats=None) -> str:
        from prompt_toolkit.formatted_text import HTML

        if stats is not None:
            self._print_status_line(stats)

        width = self._console.width - 4 if self._console.width else 76
        sep = Text("─" * width, style="dimmed")
        self._console.print(sep)
        result = self._get_session().prompt(
            HTML(f"<bold>{message}</bold> "),
            complete_style=CompleteStyle.COLUMN,
        )
        self._console.print(sep)
        return result

    def _print_status_line(self, stats) -> None:
        if stats.usage_pct >= 80:
            color = "error"
        elif stats.usage_pct >= 60:
            color = "warning"
        else:
            color = "dimmed"

        text = Text()
        text.append("  Context: ", style="dimmed")
        text.append(f"{stats.usage_pct:.0f}%", style=color)
        text.append(
            f" · {stats.total_tokens}/{stats.context_limit} tokens", style="dimmed"
        )
        text.append(f" · {stats.message_count} msgs", style="dimmed")
        self._console.print(text)

    def confirm(self, message: str) -> bool:
        from rich.prompt import Confirm
        return Confirm.ask(f"[warning]{message}[/warning]", console=self._console)


# ── formatters ────────────────────────────────────────────────────────

def format_tool_call(tool_name: str, tool_args: dict) -> Text:
    args_str = ", ".join(f"{k}={repr(v)}" for k, v in tool_args.items())
    if len(args_str) > 100:
        args_str = args_str[:97] + "..."

    icon = _tool_icon(tool_name)
    return Text.assemble(
        (f"  {icon} ", ""),
        (tool_name, "tool.name"),
        (" ", ""),
        (args_str, "tool.args"),
    )


def format_tool_result(tool_name: str, result: str, elapsed: float) -> Text:
    summary = result.replace("\n", " ")[:100]
    return Text.assemble(
        ("  └─ ", "muted"),
        (f"{elapsed:.1f}s", "tool.time"),
        ("  ", ""),
        (summary, "dimmed"),
    )


def _tool_icon(tool_name: str) -> str:
    icons = {
        "read_file": "📖",
        "write_file": "✎",
        "edit_file": "✂",
        "shell": "⚡",
        "grep": "🔍",
        "glob": "📁",
        "web_search": "🌐",
        "memory_save": "💾",
        "memory_search": "🔎",
        "task_create": "📋",
        "task_update": "✅",
        "spawn_agent": "🚀",
    }
    return icons.get(tool_name, "◆")
