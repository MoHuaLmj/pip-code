import sys
import logging
from prompt_toolkit.application import Application
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import Layout
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.layout.containers import Window
from prompt_toolkit.formatted_text import merge_formatted_text
from rich.console import Console as RichConsole
from rich.text import Text

logger = logging.getLogger(__name__)

_diff_console = RichConsole()


def _print_diff(diff_text: str, console: RichConsole | None = None) -> None:
    """Render a unified diff with red/green backgrounds for removed/added lines."""
    console = console or _diff_console
    for i, line in enumerate(diff_text.split("\n")):
        if i < 2:  # unified diff file headers (--- a/..., +++ b/...)
            style = "dim"
        elif line.startswith("@@"):
            style = "cyan"
        elif line.startswith("+"):
            style = "white on rgb(46,100,60)"
        elif line.startswith("-"):
            style = "white on rgb(120,45,50)"
        else:
            style = None
        console.print(Text(line, style=style) if style else Text(line))


def confirm_dialog(tool_name: str, command: str, danger_level: str, diff_preview: str | None = None) -> str:
    """Show a terminal confirmation dialog with arrow-key selection."""
    if diff_preview:
        print()
        _print_diff(diff_preview)
    options = [
        ("Allow once", "allow_once"),
        (f"Always allow: {tool_name} \"{command[:60]}\"", "allow_always_this"),
        (f"Always allow ALL {tool_name} commands", "allow_always_all"),
        ("Deny this time", "deny_once"),
        (f"Always deny: {tool_name} \"{_deny_pattern(command)}\"", "deny_always_this"),
    ]
    selected = [0]
    result = [None]

    icon = {"dangerous": "🔴", "sensitive": "🟡", "safe": "🟢"}.get(danger_level, "⚡")

    def _render():
        fragments: list = []
        fragments.append(("bold #ffa502", f"  ╭─ {icon} {tool_name} wants to execute ────────────\n"))
        fragments.append(("bold #ffa502", "  │\n"))
        fragments.append(("bold #ffa502", "  │  "))
        fragments.append(("#e84118", f"$ {command[:100]}"))
        fragments.append(("bold #ffa502", "\n  │\n"))
        fragments.append(("bold #ffa502", "  │  How do you want to handle this?\n"))
        fragments.append(("bold #ffa502", "  │\n"))
        for i, (label, _) in enumerate(options):
            prefix = "●" if i == selected[0] else "○"
            fragments.append(("bold #ffa502", "  │  "))
            if i == selected[0]:
                fragments.append(("reverse", f"{prefix} {label}\n"))
            else:
                fragments.append(("", f"{prefix} {label}\n"))
        fragments.append(("bold #ffa502", "  │\n"))
        fragments.append(("dim", "  ╰─ [↑↓] select  [Enter] confirm  [Esc] deny ──\n"))
        return fragments

    bindings = KeyBindings()

    @bindings.add("up")
    def _(event):
        selected[0] = (selected[0] - 1) % len(options)

    @bindings.add("down")
    def _(event):
        selected[0] = (selected[0] + 1) % len(options)

    @bindings.add("enter")
    def _(event):
        result[0] = options[selected[0]][1]
        event.app.exit()

    @bindings.add("escape")
    def _(event):
        result[0] = "deny_once"
        event.app.exit()

    @bindings.add("c-c")
    def _(event):
        result[0] = "deny_once"
        event.app.exit()

    if not sys.stdin.isatty():
        return _fallback_text_confirm(tool_name, command)

    try:
        app = Application(
            layout=Layout(Window(
                FormattedTextControl(_render),
                dont_extend_height=True,
            )),
            key_bindings=bindings,
            full_screen=False,
            erase_when_done=True,
        )
        app.run()
        if result[0]:
            return result[0]
    except Exception as e:
        logger.debug("Permission dialog failed: %s", e)

    return _fallback_text_confirm(tool_name, command)


def _deny_pattern(command: str) -> str:
    parts = command.split()
    if len(parts) <= 1:
        return f"{parts[0]} *" if parts else "*"
    if len(parts) > 2:
        return f"{parts[0]} {' '.join(parts[1:-1])} *"
    return f"{parts[0]} *"


def _fallback_text_confirm(tool_name: str, command: str) -> str:
    """Fallback for non-interactive terminals."""
    print(f"\n  ⚡ {tool_name} wants to execute:")
    print(f"    $ {command[:200]}")
    answer = input("  Allow? [y/N] ").strip().lower()
    return "allow_once" if answer in ("y", "yes") else "deny_once"
