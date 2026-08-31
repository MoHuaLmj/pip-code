import subprocess
import re
import tempfile
from pathlib import Path
from langchain_core.tools import tool
from pip_code.sandbox.runner import SandboxRunner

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

_sandbox_runner: SandboxRunner | None = None


def set_sandbox_runner(runner: SandboxRunner | None) -> None:
    global _sandbox_runner
    _sandbox_runner = runner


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
        if background and _sandbox_runner is not None:
            return "Error: background commands are disabled while sandboxing is active."
        if _sandbox_runner is not None:
            result = _sandbox_runner.run(
                ["/bin/bash", "-c", command],
                timeout=timeout,
                cwd=_sandbox_runner.policy.project_root,
            )
            if result.timed_out:
                return f"Error: command timed out (timeout={timeout}s): {command}"
            parts = []
            if result.stdout:
                parts.append(result.stdout.rstrip())
            if result.stderr:
                parts.append(f"[stderr]\n{result.stderr.rstrip()}")
            if result.truncated:
                parts.append("[output truncated by sandbox]")
            parts.append(f"[exit code: {result.returncode}]")
            return "\n".join(parts)
        if background:
            log = tempfile.NamedTemporaryFile(
                prefix="pip-shell-", suffix=".log", delete=False
            )
            proc = subprocess.Popen(
                command, shell=True, stdout=log, stderr=log,
                executable="/bin/bash", start_new_session=True,
            )
            log.close()
            return (
                f"[background] started PID {proc.pid}, output: {log.name}"
            )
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
