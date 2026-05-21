import pytest
from pip_code.tools.search import grep, glob


class TestGrep:
    def test_finds_matching_lines(self, project_root):
        (project_root / "a.py").write_text("def hello():\n    pass\n")
        result = grep("hello", path=str(project_root))
        assert "a.py" in result
        assert "hello" in result

    def test_no_matches(self, project_root):
        (project_root / "a.py").write_text("def foo():\n    pass\n")
        result = grep("nonexistent", path=str(project_root))
        assert "no matches" in result.lower()

    def test_respects_include_filter(self, project_root):
        (project_root / "a.py").write_text("hello = 1\n")
        (project_root / "b.txt").write_text("hello = 2\n")
        result = grep("hello", path=str(project_root), include="*.py")
        assert "a.py" in result
        assert "b.txt" not in result


class TestGlob:
    def test_finds_files_by_pattern(self, project_root):
        (project_root / "a.py").write_text("")
        (project_root / "b.txt").write_text("")
        result = glob("*.py", path=str(project_root))
        assert "a.py" in result
        assert "b.txt" not in result

    def test_recursive_pattern(self, project_root):
        (project_root / "sub").mkdir()
        (project_root / "sub" / "d.py").write_text("")
        result = glob("**/*.py", path=str(project_root))
        assert "d.py" in result

    def test_no_matches(self, project_root):
        result = glob("*.rs", path=str(project_root))
        assert "no matches" in result.lower()
