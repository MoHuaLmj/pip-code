from prompt_toolkit.document import Document

from pip_code.cli.slash_commands import SLASH_COMMANDS, SlashCommandCompleter


def _suggestions(text: str):
    completer = SlashCommandCompleter()
    return list(completer.get_completions(Document(text), None))


def test_slash_lists_all_commands():
    suggestions = _suggestions("/")
    assert len(suggestions) == len(SLASH_COMMANDS)
    assert {item.text for item in suggestions} >= {"/help", "/quit", "/mode ask"}


def test_prefix_filters_commands():
    suggestions = _suggestions("/mo")
    assert [item.text for item in suggestions] == [
        "/mode ask",
        "/mode auto",
        "/mode plan",
    ]


def test_argument_command_inserts_trailing_space():
    suggestions = _suggestions("/res")
    assert len(suggestions) == 1
    assert suggestions[0].text == "/resume "
    assert suggestions[0].display_text == "/resume <n>"


def test_regular_prompt_has_no_slash_suggestions():
    assert _suggestions("explain this project") == []
