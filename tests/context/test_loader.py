import pytest
from pip_code.context.loader import load_pip_md, generate_directory_tree


class TestLoadPipMd:
    def test_loads_existing(self, project_root_with_pip_md):
        content = load_pip_md(project_root_with_pip_md)
        assert "test project" in content.lower()

    def test_returns_empty_when_missing(self, project_root):
        assert load_pip_md(project_root) == ""


class TestDirectoryTree:
    def test_generates_tree(self, project_root):
        (project_root / "src" / "main.py").write_text("")
        (project_root / "README.md").write_text("")
        tree = generate_directory_tree(project_root)
        assert "src/" in tree
        assert "main.py" in tree
        assert "README.md" in tree

    def test_excludes_ignored_dirs(self, project_root):
        (project_root / "main.py").write_text("")
        (project_root / "__pycache__").mkdir()
        (project_root / ".git").mkdir()
        tree = generate_directory_tree(project_root)
        assert "main.py" in tree
        assert "__pycache__" not in tree
        assert ".git" not in tree

    def test_truncates_at_max_entries(self, project_root):
        for i in range(10):
            (project_root / f"f_{i}.txt").write_text("")
        tree = generate_directory_tree(project_root, max_entries=3)
        assert "..." in tree
