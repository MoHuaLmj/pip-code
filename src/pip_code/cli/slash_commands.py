from dataclasses import dataclass

from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.document import Document


@dataclass(frozen=True)
class SlashCommand:
    value: str
    display: str
    description: str


SLASH_COMMANDS = (
    SlashCommand("/help", "/help", "Show all slash commands"),
    SlashCommand("/quit", "/quit", "Exit Pip Code"),
    SlashCommand("/clear", "/clear", "Start a new session"),
    SlashCommand("/compress", "/compress", "Manually compress context"),
    SlashCommand("/context", "/context", "Show detailed token breakdown"),
    SlashCommand("/sessions", "/sessions", "Browse past sessions"),
    SlashCommand("/resume ", "/resume <n>", "Resume a past session"),
    SlashCommand("/fork ", "/fork <n>", "Fork a past session"),
    SlashCommand("/permissions", "/permissions", "Show permission mode and intercepts"),
    SlashCommand("/mode ask", "/mode ask", "Confirm dangerous operations"),
    SlashCommand("/mode auto", "/mode auto", "Auto-allow unless denied"),
    SlashCommand("/mode plan", "/mode plan", "Read-only planning mode"),
)


class SlashCommandCompleter(Completer):
    """Suggest slash commands only when the current input starts with `/`."""

    def get_completions(self, document: Document, complete_event):
        text = document.text_before_cursor
        if not text.startswith("/") or "\n" in text:
            return
        for command in SLASH_COMMANDS:
            if command.value.startswith(text):
                yield Completion(
                    command.value,
                    start_position=-len(text),
                    display=command.display,
                    display_meta=command.description,
                )
