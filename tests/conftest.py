import pytest
from pathlib import Path
import tempfile


@pytest.fixture
def project_root():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        (root / "src").mkdir()
        yield root


@pytest.fixture
def project_root_with_pip_md(project_root):
    (project_root / "PIP.md").write_text("# PIP.md\nThis is a test project.\n")
    return project_root
