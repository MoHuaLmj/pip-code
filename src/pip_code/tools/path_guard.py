from __future__ import annotations

from pathlib import Path

from pip_code.sandbox.policy import SandboxPolicy


_policy: SandboxPolicy | None = None


def configure_path_guard(policy: SandboxPolicy | None) -> None:
    global _policy
    _policy = policy


def resolve_tool_path(value: str) -> Path:
    path = Path(value).expanduser()
    if _policy is not None and not path.is_absolute():
        path = _policy.project_root / path
    return path.resolve(strict=False)


def guard_path(value: str, *, write: bool = False) -> tuple[Path | None, str | None]:
    path = resolve_tool_path(value)
    if _policy is None:
        return path, None
    allowed = _policy.can_write(path) if write else _policy.can_read(path)
    if allowed:
        return path, None
    operation = "write" if write else "read"
    return None, f"Error: sandbox denied {operation} access to {value}"
