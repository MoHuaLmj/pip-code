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

    def test_regex_matching(self, project_root):
        (project_root / "a.py").write_text("value = 123\nother = abc\n")
        result = grep(r"value\s*=\s*\d+", path=str(project_root), regex=True)
        assert "value = 123" in result
        assert "other" not in result

    def test_regex_stays_literal_by_default(self, project_root):
        (project_root / "a.py").write_text("x = a.b.c\n")
        result = grep("a.b.c", path=str(project_root))
        assert "a.b.c" in result

    def test_invalid_regex_returns_error(self, project_root):
        result = grep("[unclosed", path=str(project_root), regex=True)
        assert "invalid regex" in result.lower()

    def test_ignore_case(self, project_root):
        (project_root / "a.py").write_text("def Hello():\n")
        result = grep("hello", path=str(project_root), ignore_case=True)
        assert "Hello" in result

    def test_context_lines_around_match(self, project_root):
        (project_root / "a.py").write_text("one\ntwo\nthree\nfour\nfive\n")
        result = grep("three", path=str(project_root), context=1)
        assert "a.py:2- two" in result
        assert "a.py:3: three" in result
        assert "a.py:4- four" in result
        assert "a.py:1- one" not in result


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
