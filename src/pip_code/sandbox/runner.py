from __future__ import annotations

import os
import base64
import json
import shutil
import signal
import selectors
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from pip_code.config.model import SandboxConfig
from pip_code.sandbox.landlock import (
    ACCESS_FS_EXECUTE,
    ACCESS_FS_READ_DIR,
    ACCESS_FS_READ_FILE,
    ACCESS_FS_TRUNCATE,
    ACCESS_FS_WRITE_FILE,
    READ_ACCESS,
    landlock_abi,
    landlock_full_access,
)
from pip_code.sandbox.policy import SandboxPolicy, is_within


class SandboxError(RuntimeError):
    pass


@dataclass(frozen=True)
class SandboxStatus:
    enabled: bool
    requested_backend: str
    active_backend: str
    landlock_abi: int
    bubblewrap_path: str | None
    bubblewrap_error: str | None = None
    warning: str | None = None


@dataclass(frozen=True)
class SandboxResult:
    stdout: str
    stderr: str
    returncode: int
    timed_out: bool = False
    truncated: bool = False


@dataclass(frozen=True)
class WrappedCommand:
    argv: tuple[str, ...]
    env: dict[str, str]


class SandboxRunner:
    def __init__(
        self,
        policy: SandboxPolicy,
        status: SandboxStatus,
    ):
        self.policy = policy
        self.status = status

    @classmethod
    def create(
        cls,
        project_root: Path,
        config: SandboxConfig,
    ) -> "SandboxRunner":
        policy = SandboxPolicy.from_config(project_root, config)
        if not config.enabled:
            return cls(
                policy,
                SandboxStatus(False, config.backend, "none", landlock_abi(), None),
            )
        if sys.platform != "linux":
            message = "Bubblewrap/Landlock sandbox is currently supported only on Linux/WSL2"
            if config.required:
                raise SandboxError(message)
            return cls(
                policy,
                SandboxStatus(
                    True,
                    config.backend,
                    "none",
                    0,
                    None,
                    warning=message,
                ),
            )
        if config.backend not in {"auto", "bubblewrap", "landlock"}:
            raise SandboxError(f"Unknown sandbox backend: {config.backend}")

        bwrap_path = shutil.which("bwrap")
        bwrap_error = None
        if config.backend in {"auto", "bubblewrap"} and bwrap_path:
            bwrap_error = cls._probe_bubblewrap(bwrap_path, policy.network_access)
            if bwrap_error is None:
                return cls(
                    policy,
                    SandboxStatus(
                        True,
                        config.backend,
                        "bubblewrap",
                        landlock_abi(),
                        bwrap_path,
                    ),
                )
        elif config.backend == "bubblewrap":
            bwrap_error = "bubblewrap executable not found"

        abi = landlock_abi()
        if config.backend in {"auto", "landlock"} and abi > 0:
            return cls(
                policy,
                SandboxStatus(
                    True,
                    config.backend,
                    "landlock",
                    abi,
                    bwrap_path,
                    bubblewrap_error=bwrap_error,
                ),
            )

        details = bwrap_error or "Landlock is unavailable"
        message = f"No usable sandbox backend: {details}"
        if config.required:
            raise SandboxError(message)
        return cls(
            policy,
            SandboxStatus(
                True,
                config.backend,
                "none",
                abi,
                bwrap_path,
                bubblewrap_error=bwrap_error,
                warning=message,
            ),
        )

    @staticmethod
    def _probe_bubblewrap(path: str, network_access: bool) -> str | None:
        command = [
            path,
            "--ro-bind", "/", "/",
            "--dev", "/dev",
            "--proc", "/proc",
            "--unshare-user",
            "--unshare-pid",
            "--unshare-ipc",
            "--unshare-uts",
            "--unshare-cgroup-try",
            "--new-session",
            "--die-with-parent",
        ]
        if not network_access:
            command.append("--unshare-net")
        command.append("/bin/true")
        try:
            result = subprocess.run(command, capture_output=True, timeout=5, text=True)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return str(exc)
        if result.returncode == 0:
            return None
        return (result.stderr or result.stdout or f"exit code {result.returncode}").strip()

    def _readonly_paths(self) -> list[Path]:
        protected: list[Path] = []
        if self.policy.protect_git:
            protected.append(self.policy.project_root / ".git")
        if self.policy.protect_pip_config:
            protected.append(self.policy.project_root / ".pip")
        return list(dict.fromkeys(path.resolve(strict=False) for path in protected))

    def _masked_paths(self) -> list[Path]:
        protected: list[Path] = []
        for pattern in self.policy.denied_read_patterns:
            protected.extend(self.policy.project_root.glob(pattern))

        home = Path.home().resolve()
        for relative in (
            ".ssh",
            ".aws",
            ".gnupg",
            ".kube",
            ".docker",
            ".config/gcloud",
            ".netrc",
        ):
            candidate = home / relative
            if candidate.exists() and not is_within(candidate, self.policy.project_root):
                protected.append(candidate)
        return list(dict.fromkeys(path.resolve(strict=False) for path in protected))

    def _bubblewrap_argv(self, command: list[str], cwd: Path) -> list[str]:
        bwrap = self.status.bubblewrap_path
        if not bwrap:
            raise SandboxError("bubblewrap backend selected without an executable")
        argv = [
            bwrap,
            "--die-with-parent",
            "--new-session",
            "--unshare-user",
            "--unshare-pid",
            "--unshare-ipc",
            "--unshare-uts",
            "--unshare-cgroup-try",
            "--ro-bind", "/", "/",
            "--dev", "/dev",
            "--proc", "/proc",
            "--tmpfs", "/tmp",
            "--dir", "/tmp/pip-code-home",
            "--setenv", "HOME", "/tmp/pip-code-home",
            "--setenv", "TMPDIR", "/tmp",
            "--setenv", "TMP", "/tmp",
            "--setenv", "TEMP", "/tmp",
        ]
        if not self.policy.network_access:
            argv.append("--unshare-net")

        for path in self.policy.write_paths:
            if path.exists():
                argv.extend(["--bind", str(path), str(path)])
        for path in self.policy.extra_read_paths:
            if path.exists():
                argv.extend(["--ro-bind", str(path), str(path)])
        for path in self._readonly_paths():
            if path.exists():
                argv.extend(["--ro-bind", str(path), str(path)])
        for path in self._masked_paths():
            if not path.exists():
                continue
            if path.is_dir():
                argv.extend(["--tmpfs", str(path)])
            else:
                argv.extend(["--ro-bind", "/dev/null", str(path)])

        argv.extend(["--chdir", str(cwd), "--", *command])
        return self._with_prlimit(argv)

    def _landlock_read_paths(self) -> list[Path]:
        paths = [
            self.policy.project_root,
            Path("/usr"),
            Path("/bin"),
            Path("/sbin"),
            Path("/lib"),
            Path("/lib64"),
            Path("/etc"),
            Path("/dev"),
            Path("/proc"),
            Path(sys.prefix),
            Path(sys.executable).resolve(),
            *self.policy.extra_read_paths,
        ]
        for directory in os.environ.get("PATH", "").split(os.pathsep):
            if directory:
                paths.append(Path(directory).expanduser().resolve(strict=False))
        return list(dict.fromkeys(path for path in paths if path.exists()))

    def _landlock_argv(self, command: list[str]) -> list[str]:
        full_access = landlock_full_access(self.status.landlock_abi)
        rules: list[tuple[str, int]] = [
            (str(path), READ_ACCESS)
            for path in self._landlock_read_paths()
            if path != self.policy.project_root
        ]

        # Landlock rules only add permissions, so protected top-level paths
        # require splitting the project into individually granted children.
        protected_read = set(self._masked_paths())
        readonly = set(self._readonly_paths())
        if self.policy.project_root.exists():
            rules.append((str(self.policy.project_root), ACCESS_FS_READ_DIR))
            for child in self.policy.project_root.iterdir():
                resolved = child.resolve(strict=False)
                if resolved in protected_read:
                    continue
                if self.policy.mode == "workspace-write" and resolved not in readonly:
                    if child.is_dir():
                        access = full_access
                    else:
                        access = (
                            ACCESS_FS_READ_FILE
                            | ACCESS_FS_EXECUTE
                            | ACCESS_FS_WRITE_FILE
                            | ACCESS_FS_TRUNCATE
                        )
                else:
                    access = READ_ACCESS
                rules.append((str(resolved), access))
        for path in self.policy.extra_write_paths:
            if path.exists():
                rules.append((str(path), full_access))

        payload = {
            "rules": rules,
            "network_access": self.policy.network_access,
            "limits": {
                "cpu_seconds": self.policy.cpu_seconds,
                "memory_bytes": self.policy.memory_bytes,
                "max_processes": self.policy.max_processes,
                "max_open_files": self.policy.max_open_files,
                "max_file_size_bytes": self.policy.max_file_size_bytes,
            },
        }
        return [
            sys.executable,
            "-m",
            "pip_code.sandbox.landlock_exec",
            "--policy",
            self._encode_policy(payload),
            "--",
            *command,
        ]

    @staticmethod
    def _encode_policy(policy: dict) -> str:
        raw = json.dumps(policy, separators=(",", ":")).encode("utf-8")
        return base64.urlsafe_b64encode(raw).decode("ascii")

    def _with_prlimit(self, argv: list[str]) -> list[str]:
        prlimit = shutil.which("prlimit")
        if not prlimit:
            return argv
        return [
            prlimit,
            f"--cpu={self.policy.cpu_seconds}",
            f"--as={self.policy.memory_bytes}",
            f"--nofile={self.policy.max_open_files}",
            f"--fsize={self.policy.max_file_size_bytes}",
            "--",
            *argv,
        ]

    def wrap_argv(
        self,
        command: list[str],
        *,
        cwd: Path | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> WrappedCommand:
        workdir = (cwd or self.policy.project_root).resolve()
        if not is_within(workdir, self.policy.project_root):
            raise SandboxError(f"Sandbox cwd is outside the project: {workdir}")
        backend = self.status.active_backend
        if backend == "bubblewrap":
            argv = self._bubblewrap_argv(command, workdir)
        elif backend == "landlock":
            argv = self._landlock_argv(command)
        elif backend == "none":
            argv = command
        else:
            raise SandboxError(f"Unsupported active backend: {backend}")
        env = self.policy.safe_environment(extra_env)
        if backend == "landlock":
            # The helper must remain importable when running directly from a
            # source checkout, while user-provided PYTHONPATH is still dropped.
            env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
        return WrappedCommand(tuple(argv), env)

    def run(
        self,
        command: list[str],
        *,
        timeout: int,
        cwd: Path | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> SandboxResult:
        wrapped = self.wrap_argv(command, cwd=cwd, extra_env=extra_env)
        process = subprocess.Popen(
            list(wrapped.argv),
            cwd=str((cwd or self.policy.project_root).resolve()),
            env=wrapped.env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        assert process.stdout is not None
        assert process.stderr is not None
        selector = selectors.DefaultSelector()
        selector.register(process.stdout, selectors.EVENT_READ, "stdout")
        selector.register(process.stderr, selectors.EVENT_READ, "stderr")
        chunks: dict[str, list[bytes]] = {"stdout": [], "stderr": []}
        captured = 0
        truncated = False
        timed_out = False
        output_limit = self.policy.max_output_bytes
        deadline = time.monotonic() + timeout
        while selector.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0 and not timed_out:
                timed_out = True
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            events = selector.select(timeout=max(0.05, min(max(remaining, 0), 0.25)))
            for key, _ in events:
                data = os.read(key.fileobj.fileno(), 65536)
                if not data:
                    selector.unregister(key.fileobj)
                    continue
                available = max(0, output_limit - captured)
                if available:
                    kept = data[:available]
                    chunks[key.data].append(kept)
                    captured += len(kept)
                if len(data) > available:
                    truncated = True
        process.wait()
        selector.close()
        stdout = b"".join(chunks["stdout"])
        stderr = b"".join(chunks["stderr"])
        return SandboxResult(
            stdout=stdout.decode("utf-8", errors="replace"),
            stderr=stderr.decode("utf-8", errors="replace"),
            returncode=process.returncode,
            timed_out=timed_out,
            truncated=truncated,
        )

    def doctor_report(self) -> str:
        lines = [
            f"enabled: {self.status.enabled}",
            f"requested backend: {self.status.requested_backend}",
            f"active backend: {self.status.active_backend}",
            f"bubblewrap: {self.status.bubblewrap_path or 'not found'}",
            f"landlock ABI: {self.status.landlock_abi or 'unavailable'}",
            f"mode: {self.policy.mode}",
            f"network access: {self.policy.network_access}",
        ]
        if self.status.bubblewrap_error:
            lines.append(f"bubblewrap probe: {self.status.bubblewrap_error}")
        if self.status.warning:
            lines.append(f"warning: {self.status.warning}")
        return "\n".join(lines)
