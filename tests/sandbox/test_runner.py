import base64
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from pip_code.config.model import SandboxConfig
from pip_code.sandbox.runner import (
    SandboxError,
    SandboxRunner,
    SandboxStatus,
)


def _runner(project_root: Path, backend: str) -> SandboxRunner:
    policy = SandboxRunner.create(
        project_root,
        SandboxConfig(enabled=False),
    ).policy
    return SandboxRunner(
        policy,
        SandboxStatus(
            enabled=True,
            requested_backend=backend,
            active_backend=backend,
            landlock_abi=3,
            bubblewrap_path="/usr/bin/bwrap" if backend == "bubblewrap" else None,
        ),
    )


def test_bubblewrap_command_has_required_isolation(project_root):
    runner = _runner(project_root, "bubblewrap")
    wrapped = runner.wrap_argv(["/bin/echo", "ok"])
    argv = list(wrapped.argv)

    assert "--ro-bind" in argv
    assert "--unshare-user" in argv
    assert "--unshare-pid" in argv
    assert "--unshare-net" in argv
    assert "--new-session" in argv
    assert "--die-with-parent" in argv
    assert "--bind" in argv
    assert str(project_root) in argv


def test_landlock_command_contains_split_project_rules(project_root):
    (project_root / ".env").write_text("SECRET=1")
    (project_root / ".git").mkdir()
    (project_root / "src").mkdir(exist_ok=True)
    runner = _runner(project_root, "landlock")
    wrapped = runner.wrap_argv(["/bin/echo", "ok"])
    argv = list(wrapped.argv)
    payload = argv[argv.index("--policy") + 1]
    decoded = json.loads(base64.urlsafe_b64decode(payload))
    rule_paths = {path for path, _ in decoded["rules"]}

    assert str((project_root / "src").resolve()) in rule_paths
    assert str((project_root / ".git").resolve()) in rule_paths
    assert str((project_root / ".env").resolve()) not in rule_paths
    assert decoded["network_access"] is False


def test_auto_falls_back_to_landlock(project_root):
    with (
        patch("pip_code.sandbox.runner.shutil.which", return_value="/usr/bin/bwrap"),
        patch.object(SandboxRunner, "_probe_bubblewrap", return_value="userns denied"),
        patch("pip_code.sandbox.runner.landlock_abi", return_value=3),
    ):
        runner = SandboxRunner.create(project_root, SandboxConfig())
    assert runner.status.active_backend == "landlock"
    assert runner.status.bubblewrap_error == "userns denied"


def test_required_mode_fails_closed(project_root):
    with (
        patch("pip_code.sandbox.runner.shutil.which", return_value=None),
        patch("pip_code.sandbox.runner.landlock_abi", return_value=0),
    ):
        with pytest.raises(SandboxError, match="No usable sandbox"):
            SandboxRunner.create(project_root, SandboxConfig(required=True))


def test_disabled_runner_executes_and_caps_output(project_root):
    runner = SandboxRunner.create(project_root, SandboxConfig(enabled=False, max_output_bytes=1024))
    result = runner.run(
        [sys.executable, "-c", "print('x' * 5000)"],
        timeout=5,
    )
    assert result.returncode == 0
    assert result.truncated
    assert len(result.stdout.encode()) <= 1024


def test_disabled_runner_kills_timed_out_process(project_root):
    runner = SandboxRunner.create(project_root, SandboxConfig(enabled=False))
    result = runner.run(
        [sys.executable, "-c", "import time; time.sleep(10)"],
        timeout=1,
    )
    assert result.timed_out
    assert result.returncode != 0
