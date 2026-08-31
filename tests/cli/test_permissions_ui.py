import io

from rich.console import Console as RichConsole

from pip_code.cli.permissions_ui import _print_diff


def _capture_console():
    buffer = io.StringIO()
    return (
        RichConsole(file=buffer, force_terminal=True, color_system="truecolor", width=120),
        buffer,
    )


def test_added_and_removed_lines_get_background_colors():
    console, buffer = _capture_console()
    _print_diff(
        "--- a/src.py\n+++ b/src.py\n@@ -1 +1 @@\n-old line\n+new line\n context",
        console=console,
    )
    out = buffer.getvalue()
    assert "old line" in out and "new line" in out
    assert out.count("48;2;") >= 2  # truecolor backgrounds on both +/- lines


def test_headers_and_hunk_markers_are_not_background_colored():
    console, buffer = _capture_console()
    _print_diff("--- a/src.py\n+++ b/src.py\n@@ -1 +1 @@\n+new", console=console)
    out = buffer.getvalue()
    header_lines = [ln for ln in out.split("\n") if "a/src.py" in ln or "b/src.py" in ln]
    for ln in header_lines:
        assert "48;2;" not in ln  # headers stay dim, no background
    assert "\x1b[36m" in out  # hunk marker rendered cyan


def test_plain_console_output_without_ansi_does_not_crash():
    buffer = io.StringIO()
    console = RichConsole(file=buffer, force_terminal=False, width=120)
    _print_diff("--- a/f\n+++ b/f\n@@ -1 +1 @@\n-x\n+y", console=console)
    assert "-x" in buffer.getvalue() and "+y" in buffer.getvalue()
