import pytest
from pip_code.context.hook import HookManager, HookResult
from pip_code.config.model import HooksConfig, HookConfig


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
