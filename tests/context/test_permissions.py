import pytest
from pathlib import Path
from pip_code.context.permissions import PermissionManager
from pip_code.config.model import PermissionRule


class TestRuleLoading:
    def test_load_from_toml_file(self, tmp_path):
        file = tmp_path / "permissions.toml"
        file.write_text("""
default_mode = "auto"
[[rules]]
tool = "shell"
pattern = "rm *"
action = "deny"
[[rules]]
tool = "shell"
pattern = "git *"
action = "allow"
""")
        rules, mode = PermissionManager._load_rules_file(file)
        assert mode == "auto"
        assert len(rules) == 2
        assert rules[0].tool == "shell"
        assert rules[0].pattern == "rm *"
        assert rules[0].action == "deny"

    def test_missing_file_returns_empty(self, tmp_path):
        rules, mode = PermissionManager._load_rules_file(tmp_path / "nonexistent.toml")
        assert rules == []
        assert mode == ""

    def test_invalid_toml_returns_empty(self, tmp_path):
        file = tmp_path / "bad.toml"
        file.write_text("[[rules]\ntool = ")
        rules, mode = PermissionManager._load_rules_file(file)
        assert rules == []
        assert mode == ""


class TestRuleMatching:
    def test_deny_checked_first(self, tmp_path):
        mgr = PermissionManager(tmp_path)
        mgr._rules = [
            PermissionRule(tool="shell", pattern="*", action="allow"),
            PermissionRule(tool="shell", pattern="rm *", action="deny"),
        ]
        result = mgr.check("shell", "rm -rf build/")
        assert result is not None
        assert result.action == "deny"

    def test_wildcard_matching(self, tmp_path):
        mgr = PermissionManager(tmp_path)
        mgr._rules = [
            PermissionRule(tool="shell", pattern="npm run *", action="allow"),
        ]
        result = mgr.check("shell", "npm run test")
        assert result is None  # allowed

    def test_no_match_returns_none(self, tmp_path):
        mgr = PermissionManager(tmp_path)
        result = mgr.check("unknown_tool", "some_arg")
        assert result is None  # no rule matches, safe tool -> allowed

    def test_builtin_dangerous_denied(self, tmp_path):
        mgr = PermissionManager(tmp_path)
        result = mgr.check("shell", "rm -rf /")
        assert result is not None
        assert result.action == "deny"


class TestDangerClassification:
    def test_shell_dangerous_commands(self, tmp_path):
        mgr = PermissionManager(tmp_path)
        assert mgr.classify_danger("shell", "rm -rf /") == "dangerous"
        assert mgr.classify_danger("shell", "sudo rm something") == "dangerous"

    def test_read_env_is_dangerous(self, tmp_path):
        mgr = PermissionManager(tmp_path)
        assert mgr.classify_danger("read_file", ".env") == "dangerous"
        assert mgr.classify_danger("read_file", "credentials.json") == "dangerous"

    def test_write_outside_project_is_dangerous(self, tmp_path):
        mgr = PermissionManager(tmp_path)
        assert mgr.classify_danger("write_file", "/etc/passwd") == "dangerous"

    def test_shell_normal_command_is_sensitive(self, tmp_path):
        mgr = PermissionManager(tmp_path)
        assert mgr.classify_danger("shell", "npm run test") == "sensitive"

    def test_read_project_file_is_safe(self, tmp_path):
        mgr = PermissionManager(tmp_path)
        project_file = str(tmp_path / "src" / "main.py")
        assert mgr.classify_danger("read_file", project_file) == "safe"

    def test_grep_glob_is_safe(self, tmp_path):
        mgr = PermissionManager(tmp_path)
        assert mgr.classify_danger("grep", "some pattern") == "safe"

    def test_task_memory_safe(self, tmp_path):
        mgr = PermissionManager(tmp_path)
        assert mgr.classify_danger("task_create", "") == "safe"
        assert mgr.classify_danger("memory_save", "") == "safe"


class TestMode:
    def test_plan_mode_blocks_write(self, tmp_path):
        mgr = PermissionManager(tmp_path)
        mgr.set_mode("plan")
        result = mgr.check("write_file", str(tmp_path / "new.py"))
        assert result is not None
        assert result.action == "deny"

    def test_plan_mode_allows_read(self, tmp_path):
        mgr = PermissionManager(tmp_path)
        mgr.set_mode("plan")
        result = mgr.check("read_file", str(tmp_path / "main.py"))
        assert result is None

    def test_auto_mode_skips_ask(self, tmp_path):
        mgr = PermissionManager(tmp_path)
        mgr.set_mode("auto")
        mgr._rules = [PermissionRule(tool="shell", pattern="*", action="ask")]
        result = mgr.check("shell", "npm test")
        assert result is None
