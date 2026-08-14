from __future__ import annotations

import fnmatch
import os
from dataclasses import dataclass
from pathlib import Path

from pip_code.config.model import SandboxConfig


def resolve_policy_path(value: str | Path, project_root: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = project_root / path
    return path.resolve(strict=False)


def is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


@dataclass(frozen=True)
class SandboxPolicy:
    project_root: Path
    mode: str
    network_access: bool
    protect_git: bool
    protect_pip_config: bool
    denied_read_patterns: tuple[str, ...]
    extra_read_paths: tuple[Path, ...]
    extra_write_paths: tuple[Path, ...]
    pass_env: tuple[str, ...]
    cpu_seconds: int
    memory_bytes: int
    max_processes: int
    max_open_files: int
    max_file_size_bytes: int
    max_output_bytes: int

    @classmethod
    def from_config(cls, project_root: Path, config: SandboxConfig) -> "SandboxPolicy":
        root = project_root.resolve()
        if config.mode not in {"read-only", "workspace-write"}:
            raise ValueError(f"Unsupported sandbox mode: {config.mode}")
        return cls(
            project_root=root,
            mode=config.mode,
            network_access=config.network_access,
            protect_git=config.protect_git,
            protect_pip_config=config.protect_pip_config,
            denied_read_patterns=tuple(config.denied_read_patterns),
            extra_read_paths=tuple(
                resolve_policy_path(path, root) for path in config.extra_read_paths
            ),
            extra_write_paths=tuple(
                resolve_policy_path(path, root) for path in config.extra_write_paths
            ),
            pass_env=tuple(config.pass_env),
            cpu_seconds=config.cpu_seconds,
            memory_bytes=config.memory_mb * 1024 * 1024,
            max_processes=config.max_processes,
            max_open_files=config.max_open_files,
            max_file_size_bytes=config.max_file_size_mb * 1024 * 1024,
            max_output_bytes=config.max_output_bytes,
        )

    @property
    def write_paths(self) -> tuple[Path, ...]:
        paths = list(self.extra_write_paths)
        if self.mode == "workspace-write":
            paths.insert(0, self.project_root)
        return tuple(dict.fromkeys(paths))

    def safe_environment(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        env = {name: os.environ[name] for name in self.pass_env if name in os.environ}
        env.setdefault("PATH", os.defpath)
        if extra:
            env.update({str(key): str(value) for key, value in extra.items()})
        return env

    def denied_read(self, path: Path) -> bool:
        try:
            relative = path.relative_to(self.project_root)
        except ValueError:
            relative = path
        relative_text = relative.as_posix()
        return any(
            fnmatch.fnmatch(path.name, pattern)
            or fnmatch.fnmatch(relative_text, pattern)
            for pattern in self.denied_read_patterns
        )

    def can_read(self, path: Path) -> bool:
        resolved = path.resolve(strict=False)
        if self.denied_read(resolved):
            return False
        return is_within(resolved, self.project_root) or any(
            is_within(resolved, root) for root in self.extra_read_paths
        )

    def can_write(self, path: Path) -> bool:
        resolved = path.resolve(strict=False)
        if not any(is_within(resolved, root) for root in self.write_paths):
            return False
        if self.protect_git and is_within(resolved, self.project_root / ".git"):
            return False
        if self.protect_pip_config and is_within(resolved, self.project_root / ".pip"):
            return False
        return not self.denied_read(resolved)
