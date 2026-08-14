import sys

import pytest

from pip_code.config.model import SandboxConfig
from pip_code.sandbox.landlock import landlock_abi
from pip_code.sandbox.runner import SandboxRunner


pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux sandbox only")


def test_landlock_blocks_host_write_and_network(project_root, tmp_path):
    if landlock_abi() <= 0:
        pytest.skip("Landlock unavailable")
    source_dir = project_root / "src"
    source_dir.mkdir(exist_ok=True)
    (project_root / ".env").write_text("TOKEN=secret")
    git_dir = project_root / ".git"
    git_dir.mkdir()
    (git_dir / "config").write_text("safe")
    outside = tmp_path / "outside.txt"
    runner = SandboxRunner.create(
        project_root,
        SandboxConfig(backend="landlock", required=True),
    )

    allowed = runner.run(
        ["/bin/bash", "-c", "printf ok > src/inside.txt"],
        timeout=5,
    )
    denied = runner.run(
        ["/bin/bash", "-c", f"printf blocked > {outside}"],
        timeout=5,
    )
    network = runner.run(
        [sys.executable, "-c", "import socket; socket.socket()"],
        timeout=5,
    )
    protected = runner.run(
        ["/bin/bash", "-c", "printf changed > .git/config"],
        timeout=5,
    )
    secret = runner.run(["/bin/cat", ".env"], timeout=5)

    assert allowed.returncode == 0
    assert (source_dir / "inside.txt").read_text() == "ok"
    assert denied.returncode != 0
    assert not outside.exists()
    assert network.returncode != 0
    assert protected.returncode != 0
    assert (git_dir / "config").read_text() == "safe"
    assert secret.returncode != 0
    assert "secret" not in secret.stdout
