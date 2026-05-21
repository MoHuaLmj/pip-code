import pytest
from pip_code.tools.shell import shell, _is_dangerous


class TestDangerousCheck:
    def test_detects_rm_rf_root(self):
        assert _is_dangerous("rm -rf /")

    def test_detects_sudo_rm(self):
        assert _is_dangerous("sudo rm -rf /tmp")

    def test_safe_commands_pass(self):
        assert not _is_dangerous("ls -la")
        assert not _is_dangerous("git status")


class TestShellTool:
    def test_executes_simple_command(self):
        result = shell("echo hello")
        assert "hello" in result

    def test_captures_exit_code(self):
        result = shell("bash -c 'exit 1'")
        assert "exit code: 1" in result

    def test_dangerous_command_blocked(self):
        result = shell("rm -rf /")
        assert "dangerous" in result.lower()

    def test_timeout(self):
        result = shell("sleep 10", timeout=1)
        assert "timeout" in result.lower()
