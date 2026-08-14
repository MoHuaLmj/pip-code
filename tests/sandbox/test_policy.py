from pathlib import Path

from pip_code.config.model import SandboxConfig
from pip_code.sandbox.policy import SandboxPolicy


def test_policy_defaults_to_workspace_only(project_root, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret")
    policy = SandboxPolicy.from_config(project_root, SandboxConfig())

    assert policy.can_read(project_root / "README.md")
    assert policy.can_write(project_root / "src" / "new.py")
    assert not policy.can_read(project_root / ".env")
    assert not policy.can_read(project_root.parent / "secret.txt")
    assert not policy.can_write(project_root / ".git" / "config")
    assert "ANTHROPIC_API_KEY" not in policy.safe_environment()


def test_read_only_mode_blocks_writes(project_root):
    policy = SandboxPolicy.from_config(
        project_root,
        SandboxConfig(mode="read-only"),
    )
    assert policy.can_read(project_root / "a.py")
    assert not policy.can_write(project_root / "a.py")


def test_explicit_extra_paths(project_root, tmp_path):
    external = tmp_path / "external"
    external.mkdir()
    policy = SandboxPolicy.from_config(
        project_root,
        SandboxConfig(
            extra_read_paths=[str(external)],
            extra_write_paths=[str(external)],
        ),
    )
    assert policy.can_read(external / "input.txt")
    assert policy.can_write(external / "output.txt")
