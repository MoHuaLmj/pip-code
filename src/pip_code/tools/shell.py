import subprocess
import re
from langchain_core.tools import tool

DANGEROUS_PATTERNS = [
    r"rm\s+(-[rRf]+\s+)*/",
    r"dd\s+if=",
    r"mkfs\.",
    r">\s*/dev/sd",
    r"chmod\s+(-[rR]\s+)?777\s+/",
    r":(){ :|:& };:",
    r"\bshutdown\b",
    r"\breboot\b",
    r"sudo\s+rm",
]


def _is_dangerous(command: str) -> bool:
    for pat in DANGEROUS_PATTERNS:
        if re.search(pat, command):
            return True
    return False


def shell(command: str, timeout: int = 120, background: bool = False, force: bool = False) -> str:
    """Execute a bash command and return stdout + stderr + exit code.

    Args:
        command: The shell command to execute.
        timeout: Maximum execution time in seconds (default 120).
        background: If True, run in background and return immediately.
        force: If True, skip dangerous command check.
    """
    if not force and _is_dangerous(command):
        return (
            "Error: this command matches dangerous patterns. "
            "Re-run with force=True or add the command pattern to "
            "allowed_commands in pip.toml."
        )
    try:
        result = subprocess.run(
            command, shell=True, capture_output=True, text=True,
            timeout=timeout, executable="/bin/bash",
        )
        parts = []
        if result.stdout:
            parts.append(result.stdout.rstrip())
        if result.stderr:
            parts.append(f"[stderr]\n{result.stderr.rstrip()}")
        parts.append(f"[exit code: {result.returncode}]")
        return "\n".join(parts)
    except subprocess.TimeoutExpired:
        return f"Error: command timed out (timeout={timeout}s): {command}"
    except Exception as e:
        return f"Error executing command: {e}"


shell_tool = tool(shell)
