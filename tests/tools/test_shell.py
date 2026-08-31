import pytest
from unittest.mock import MagicMock
from pip_code.sandbox.runner import SandboxResult
from pip_code.tools.shell import shell, _is_dangerous, set_sandbox_runner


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

    def test_uses_configured_sandbox(self):
        runner = MagicMock()
        runner.policy.project_root = "/project"
        runner.run.return_value = SandboxResult(
            stdout="sandboxed\n",
            stderr="",
            returncode=0,
        )
        set_sandbox_runner(runner)
        try:
            result = shell("echo hello")
        finally:
            set_sandbox_runner(None)

        assert "sandboxed" in result
        runner.run.assert_called_once()

    def test_background_is_rejected_in_sandbox(self):
        runner = MagicMock()
        runner.policy.project_root = "/project"
        set_sandbox_runner(runner)
        try:
            result = shell("sleep 1", background=True)
        finally:
            set_sandbox_runner(None)
        assert "background commands are disabled" in result

    def test_background_returns_pid_and_log_path(self, monkeypatch):
        proc = MagicMock()
        proc.pid = 4242
        popen_calls = []

        def fake_popen(*args, **kwargs):
            popen_calls.append(kwargs)
            return proc

        monkeypatch.setattr("pip_code.tools.shell.subprocess.Popen", fake_popen)
        result = shell("long running task", background=True)

        assert "PID 4242" in result
        assert "output:" in result
        assert len(popen_calls) == 1
        assert popen_calls[0]["stdout"] is popen_calls[0]["stderr"]
        assert popen_calls[0]["start_new_session"] is True
