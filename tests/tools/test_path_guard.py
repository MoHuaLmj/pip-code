from pip_code.config.model import SandboxConfig
from pip_code.sandbox.policy import SandboxPolicy
from pip_code.tools.file import read_file, write_file
from pip_code.tools.path_guard import configure_path_guard
from pip_code.tools.search import grep


def test_file_and_search_tools_obey_workspace_boundary(project_root, tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    inside = project_root / "inside.txt"
    inside.write_text("hello")
    configure_path_guard(SandboxPolicy.from_config(project_root, SandboxConfig()))
    try:
        assert "hello" in read_file("inside.txt")
        assert "sandbox denied" in read_file(str(outside))
        assert "sandbox denied" in write_file(str(outside), "changed")
        assert "sandbox denied" in grep("secret", path=str(tmp_path))
        assert outside.read_text() == "secret"
    finally:
        configure_path_guard(None)


def test_sensitive_dotenv_is_not_readable(project_root):
    env_file = project_root / ".env"
    env_file.write_text("TOKEN=secret")
    configure_path_guard(SandboxPolicy.from_config(project_root, SandboxConfig()))
    try:
        assert "sandbox denied" in read_file(str(env_file))
    finally:
        configure_path_guard(None)
