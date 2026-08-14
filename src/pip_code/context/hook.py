import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from pip_code.config.model import HookConfig, HooksConfig
from pip_code.sandbox.runner import SandboxRunner


@dataclass
class HookResult:
    continue_: bool = True
    reason: str | None = None
    context: str | None = None


def _get_hook_config(cfg: HooksConfig, event: str) -> HookConfig | None:
    mapping = {
        "SessionStart": cfg.SessionStart,
        "SessionStop": cfg.SessionStop,
        "PreToolUse": cfg.PreToolUse,
        "PostToolUse": cfg.PostToolUse,
        "UserPromptSubmit": cfg.UserPromptSubmit,
    }
    hook = mapping.get(event)
    if hook is None or not hook.command:
        return None
    return hook


def _build_env(event: str, context: dict, project_root: str, thread_id: str) -> dict:
    env = os.environ.copy()
    env["PIP_HOOK_EVENT"] = event
    env["PIP_PROJECT_ROOT"] = project_root
    env["PIP_THREAD_ID"] = thread_id
    if "tool_name" in context:
        env["PIP_TOOL_NAME"] = context["tool_name"]
    if "tool_args" in context:
        env["PIP_TOOL_ARGS"] = json.dumps(context["tool_args"])
    if "tool_result" in context:
        env["PIP_TOOL_RESULT"] = str(context["tool_result"])[:500]
    if "tool_elapsed" in context:
        env["PIP_TOOL_ELAPSED"] = str(context["tool_elapsed"])
    if "prompt" in context:
        env["PIP_PROMPT"] = context["prompt"]
    return env


class HookManager:
    def __init__(
        self,
        hooks_config: HooksConfig,
        project_root: str = "",
        thread_id: str = "",
        sandbox_runner: SandboxRunner | None = None,
    ):
        self.config = hooks_config
        self.project_root = project_root
        self.thread_id = thread_id
        self.sandbox_runner = sandbox_runner

    def run(self, event: str, context: dict | None = None) -> HookResult:
        hook = _get_hook_config(self.config, event)
        if hook is None:
            return HookResult()

        ctx = context or {}
        env = _build_env(event, ctx, self.project_root, self.thread_id)

        try:
            if self.sandbox_runner is not None:
                sandbox_result = self.sandbox_runner.run(
                    ["/bin/bash", "-c", hook.command],
                    timeout=hook.timeout,
                    cwd=Path(self.project_root) if self.project_root else None,
                    extra_env={
                        key: value for key, value in env.items() if key.startswith("PIP_")
                    },
                )
                if sandbox_result.timed_out:
                    raise subprocess.TimeoutExpired(hook.command, hook.timeout)
                stdout = sandbox_result.stdout.strip()
            else:
                proc = subprocess.run(
                    hook.command,
                    shell=True,
                    capture_output=True,
                    text=True,
                    timeout=hook.timeout,
                    env=env,
                    executable="/bin/bash",
                )
                stdout = proc.stdout.strip()
            if not stdout:
                return HookResult()
            try:
                data = json.loads(stdout)
            except json.JSONDecodeError:
                if hook.on_error == "block":
                    return HookResult(
                        continue_=False,
                        reason=f"Invalid JSON from hook: {stdout[:100]}",
                    )
                return HookResult()
            return HookResult(
                continue_=data.get("continue", True),
                reason=data.get("reason"),
                context=data.get("context"),
            )
        except subprocess.TimeoutExpired:
            if hook.on_error == "block":
                return HookResult(
                    continue_=False,
                    reason=f"Hook timeout after {hook.timeout}s",
                )
            return HookResult()
        except Exception as e:
            if hook.on_error == "block":
                return HookResult(continue_=False, reason=f"Hook error: {e}")
            return HookResult()
