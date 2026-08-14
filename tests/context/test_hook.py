import pytest
from unittest.mock import MagicMock
from pip_code.context.hook import HookManager, HookResult
from pip_code.config.model import HooksConfig, HookConfig
from pip_code.sandbox.runner import SandboxResult


class TestHookManager:
    def test_no_hooks_configured_returns_continue(self):
        mgr = HookManager(HooksConfig())
        result = mgr.run("PreToolUse", {"tool_name": "read_file"})
        assert result.continue_
        assert result.reason is None

    def test_hook_returns_continue(self):
        cfg = HooksConfig(
            PreToolUse=HookConfig(
                command='echo \'{"continue": true, "context": "ok"}\'',
                timeout=5,
            )
        )
        mgr = HookManager(cfg)
        result = mgr.run("PreToolUse", {"tool_name": "read_file"})
        assert result.continue_
        assert result.context == "ok"

    def test_hook_returns_block(self):
        cfg = HooksConfig(
            PreToolUse=HookConfig(
                command='echo \'{"continue": false, "reason": "shell blocked"}\'',
                on_error="block",
            )
        )
        mgr = HookManager(cfg)
        result = mgr.run("PreToolUse", {"tool_name": "shell"})
        assert not result.continue_
        assert "shell blocked" in result.reason

    def test_hook_timeout(self):
        cfg = HooksConfig(
            PreToolUse=HookConfig(
                command="sleep 10",
                timeout=1,
                on_error="block",
            )
        )
        mgr = HookManager(cfg)
        result = mgr.run("PreToolUse", {"tool_name": "read_file"})
        assert not result.continue_
        assert "timeout" in result.reason.lower()

    def test_hook_invalid_json_returns_continue_on_warn(self):
        cfg = HooksConfig(
            PreToolUse=HookConfig(
                command="echo 'not json'",
                on_error="warn",
            )
        )
        mgr = HookManager(cfg)
        result = mgr.run("PreToolUse", {"tool_name": "read_file"})
        assert result.continue_

    def test_environment_variables_set(self):
        cfg = HooksConfig(
            PreToolUse=HookConfig(
                command='echo "{\\"continue\\": true, \\"context\\": \\"$PIP_TOOL_NAME\\"}"',
            )
        )
        mgr = HookManager(cfg, project_root="/test/project", thread_id="t1")
        result = mgr.run("PreToolUse", {"tool_name": "grep"})
        assert result.context == "grep"

    def test_hook_uses_sandbox_runner(self, project_root):
        runner = MagicMock()
        runner.run.return_value = SandboxResult(
            stdout='{"continue": true, "context": "sandboxed"}\n',
            stderr="",
            returncode=0,
        )
        cfg = HooksConfig(PreToolUse=HookConfig(command="check-tool"))
        mgr = HookManager(
            cfg,
            project_root=str(project_root),
            sandbox_runner=runner,
        )

        result = mgr.run("PreToolUse", {"tool_name": "shell"})

        assert result.context == "sandboxed"
        args, kwargs = runner.run.call_args
        assert args[0] == ["/bin/bash", "-c", "check-tool"]
        assert kwargs["extra_env"]["PIP_TOOL_NAME"] == "shell"
