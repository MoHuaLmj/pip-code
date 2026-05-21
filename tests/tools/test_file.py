import pytest
from pip_code.tools.file import read_file, write_file, edit_file


class TestReadFile:
    def test_read_entire_file(self, project_root):
        f = project_root / "test.txt"
        f.write_text("line one\nline two\nline three\n")
        result = read_file(str(f))
        assert "line one" in result
        assert "line two" in result
        assert "line three" in result

    def test_read_with_offset_and_limit(self, project_root):
        f = project_root / "test.txt"
        f.write_text("\n".join(f"line {i}" for i in range(1, 11)))
        result = read_file(str(f), offset=5, limit=2)
        lines = result.strip().split("\n")
        assert len(lines) == 2
        assert "line 5" in lines[0]

    def test_read_nonexistent_file(self, project_root):
        result = read_file(str(project_root / "nope.txt"))
        assert "Error" in result


class TestWriteFile:
    def test_write_new_file(self, project_root):
        f = project_root / "out.txt"
        result = write_file(str(f), "hello world")
        assert f.read_text() == "hello world"
        assert "success" in result.lower()

    def test_overwrite_existing(self, project_root):
        f = project_root / "out.txt"
        f.write_text("old")
        write_file(str(f), "new")
        assert f.read_text() == "new"


class TestEditFile:
    def test_edit_replaces_unique_string(self, project_root):
        f = project_root / "code.py"
        f.write_text("def foo():\n    return 1\n")
        result = edit_file(str(f), "return 1", "return 2")
        assert f.read_text() == "def foo():\n    return 2\n"
        assert "success" in result.lower()

    def test_edit_fails_non_unique_string(self, project_root):
        f = project_root / "code.py"
        f.write_text("x = 1\ny = 1\n")
        result = edit_file(str(f), "1", "2")
        assert "not unique" in result.lower()
        assert f.read_text() == "x = 1\ny = 1\n"  # unchanged

    def test_edit_fails_missing_string(self, project_root):
        f = project_root / "code.py"
        f.write_text("pass\n")
        result = edit_file(str(f), "return 1", "return 2")
        assert "not found" in result.lower()
