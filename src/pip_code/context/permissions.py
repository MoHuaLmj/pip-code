import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from pip_code.config.model import PermissionRule

logger = logging.getLogger(__name__)

# Built-in deny patterns (hardcoded, evaluated first)
_BUILTIN_DENY_PATTERNS = [
    (re.compile(r"rm\s+(-[rRf]+\s+)*/"), "shell"),
    (re.compile(r"dd\s+if="), "shell"),
    (re.compile(r"mkfs\."), "shell"),
    (re.compile(r">\s*/dev/sd"), "shell"),
    (re.compile(r"chmod\s+(-[rR]\s+)?777\s+/"), "shell"),
    (re.compile(r":\(\)\s*\{ :\|:& \};:"), "shell"),
    (re.compile(r"\bshutdown\b"), "shell"),
    (re.compile(r"\breboot\b"), "shell"),
    (re.compile(r"sudo\s+rm"), "shell"),
]

_SENSITIVE_FILE_PATTERNS = [
    re.compile(r"(^|/)\.env(\..*)?$"),
    re.compile(r"(^|/)credentials(\..*)?$"),
    re.compile(r"(^|/)secret.*\.key$"),
    re.compile(r"(^|/)id_rsa"),
    re.compile(r"(^|/)\.ssh/"),
]

# Output redirection, heredocs and tee all create/overwrite files via shell,
# bypassing the write_file diff-preview review path
_SHELL_WRITE_PATTERN = re.compile(r">{1,2}\s*\S|<<|\btee\b")

_SAFE_TOOLS = {
    "grep", "glob", "task_create", "task_update", "task_list",
    "memory_save", "memory_update", "memory_search", "memory_delete",
    "skill_load", "skill_list", "spawn_agent", "context_status",
}


def _wildcard_match(pattern: str, value: str) -> bool:
    if pattern == "*":
        return True
    regex = re.escape(pattern).replace(r"\*", ".*")
    return bool(re.match(f"^{regex}$", value, re.IGNORECASE))


def _is_outside_project(path_str: str, project_root: Path) -> bool:
    try:
        resolved = Path(path_str).expanduser().resolve()
        return not resolved.is_relative_to(project_root.resolve())
    except Exception:
        return True


@dataclass
class CheckResult:
    action: str       # allow | ask | deny
    reason: str = ""


class PermissionManager:
    def __init__(
        self,
        project_root: Path,
        user_config_dir: Optional[Path] = None,
    ):
        self.project_root = project_root
        self.user_config_dir = user_config_dir
        self._rules: list[PermissionRule] = []
        self._mode: str = "ask"
        self._intercept_log: list[dict] = []
        self._session_allow_once: set[tuple[str, str]] = set()
        self._load_rules()

    # -- rule loading -------------------------------------------------

    def _load_rules(self) -> None:
        files: list[Path] = []
        if self.user_config_dir:
            files.append(self.user_config_dir / "permissions.toml")
        files.append(self.project_root / ".pip" / "permissions.toml")

        all_rules: list[PermissionRule] = []
        for f in files:
            rules, mode = self._load_rules_file(f)
            all_rules.extend(rules)
            if mode:
                self._mode = mode

        self._rules = all_rules

    @staticmethod
    def _load_rules_file(path: Path) -> tuple[list[PermissionRule], str]:
        if not path.exists():
            return [], ""
        try:
            import tomllib
        except ImportError:
            import tomli as tomllib
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        except Exception as e:
            logger.warning("Failed to parse permissions file %s: %s", path, e)
            return [], ""

        mode = data.get("default_mode", "")
        rules_data = data.get("rules", data.get("rule", []))
        if isinstance(rules_data, dict):
            rules_data = [rules_data]
        rules = [
            PermissionRule(
                tool=r.get("tool", "*"),
                pattern=r.get("pattern", "*"),
                action=r.get("action", "ask"),
            )
            for r in rules_data
        ]
        return rules, mode

    def write_rule(self, tool: str, pattern: str, action: str) -> None:
        rules_dir = self.project_root / ".pip"
        rules_dir.mkdir(parents=True, exist_ok=True)
        rules_file = rules_dir / "permissions.toml"

        # json.dumps escapes quotes/backslashes — a raw pattern would break TOML
        new_rule = (
            f"\n[[rules]]\ntool = {json.dumps(tool)}\n"
            f"pattern = {json.dumps(pattern)}\naction = {json.dumps(action)}\n"
        )
        with open(rules_file, "a", encoding="utf-8") as f:
            f.write(new_rule)

        self._rules.append(PermissionRule(tool=tool, pattern=pattern, action=action))

    # -- mode ---------------------------------------------------------

    def set_mode(self, mode: str) -> None:
        if mode in ("ask", "auto", "plan"):
            self._mode = mode

    def get_mode(self) -> str:
        return self._mode

    # -- danger classification ----------------------------------------

    def classify_danger(self, tool_name: str, arg_summary: str) -> str:
        # Check built-in dangerous patterns
        for pat, tname in _BUILTIN_DENY_PATTERNS:
            if tname == tool_name and pat.search(arg_summary):
                return "dangerous"

        if tool_name == "shell":
            if _SHELL_WRITE_PATTERN.search(arg_summary):
                return "dangerous"
            return "sensitive"

        if tool_name in ("read_file", "write_file", "edit_file"):
            if tool_name in ("write_file", "edit_file"):
                if _is_outside_project(arg_summary, self.project_root):
                    return "dangerous"
                return "sensitive"
            for pat in _SENSITIVE_FILE_PATTERNS:
                if pat.search(arg_summary):
                    return "dangerous"
            return "safe"

        # Substring match: MCP tools carry a server prefix (e.g. web_web_search)
        if "web_search" in tool_name or "web_fetch" in tool_name:
            return "dangerous"

        if tool_name in _SAFE_TOOLS:
            return "safe"

        return "safe"

    # -- rule matching ------------------------------------------------

    def check(self, tool_name: str, arg_summary: str):
        # 1. Built-in deny
        for pat, tname in _BUILTIN_DENY_PATTERNS:
            if tname == tool_name and pat.search(arg_summary):
                reason = f"Built-in deny: dangerous command"
                self._log(tool_name, arg_summary, "deny", reason)
                return CheckResult(action="deny", reason=reason)

        # 2. Plan mode: read-only — only known safe/read tools pass, so
        #    MCP tools of any naming are blocked as well
        if self._mode == "plan":
            if tool_name not in (_SAFE_TOOLS | {"read_file"}):
                reason = "Plan mode: writes and executes are blocked"
                self._log(tool_name, arg_summary, "deny", reason)
                return CheckResult(action="deny", reason=reason)

        # 3. User deny rules (first)
        for rule in self._rules:
            if rule.action == "deny" and self._match_rule(rule, tool_name, arg_summary):
                reason = f"User deny: {rule.tool} / {rule.pattern}"
                self._log(tool_name, arg_summary, "deny", reason)
                return CheckResult(action="deny", reason=reason)

        # 4. User allow rules
        for rule in self._rules:
            if rule.action == "allow" and self._match_rule(rule, tool_name, arg_summary):
                return None  # allowed

        # 5. Session allow_once
        if (tool_name, arg_summary[:100]) in self._session_allow_once:
            return None

        # 6. Auto mode
        if self._mode == "auto":
            return None

        # 7. Classify danger
        danger = self.classify_danger(tool_name, arg_summary)
        if danger == "safe":
            return None

        reason = f"Danger level: {danger}"
        return CheckResult(action="ask", reason=reason)

    def _match_rule(self, rule: PermissionRule, tool_name: str, arg_summary: str) -> bool:
        if not _wildcard_match(rule.tool, tool_name):
            return False
        if rule.action == "deny":
            # Deny rules match anywhere in the argument so compound commands
            # (e.g. `cd /tmp && rm -rf x`) cannot bypass a `rm *` deny
            regex = re.escape(rule.pattern).replace(r"\*", ".*")
            return bool(re.search(regex, arg_summary, re.IGNORECASE))
        return _wildcard_match(rule.pattern, arg_summary)

    # -- session allow_once -------------------------------------------

    def mark_allow_once(self, tool_name: str, arg_summary: str) -> None:
        self._session_allow_once.add((tool_name, arg_summary[:100]))

    # -- intercept log ------------------------------------------------

    def _log(self, tool_name: str, tool_args: str, action: str, reason: str) -> None:
        import time
        self._intercept_log.append({
            "timestamp": time.time(),
            "tool_name": tool_name,
            "tool_args": tool_args[:200],
            "action": action,
            "reason": reason,
        })

    def get_recent_intercepts(self, count: int = 10) -> list[dict]:
        return self._intercept_log[-count:]
