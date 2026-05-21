import pytest
import tempfile
from pathlib import Path
from pip_code.context.memory import MemoryManager


class TestMemoryManager:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.mgr = MemoryManager(self.tmp / "memory")

    def test_init_creates_dir_and_empty_index(self):
        assert self.mgr.memory_dir.exists()
        assert self.mgr.get_index() == ""

    def test_save_and_get_index(self):
        self.mgr.save("test-mem", "user", "content here", "test description")
        index = self.mgr.get_index()
        assert "test-mem" in index
        assert "test description" in index
        file_path = self.mgr.memory_dir / "test-mem.md"
        assert file_path.exists()
        content = file_path.read_text()
        assert "content here" in content
        assert "type: user" in content

    def test_save_duplicate_name_raises(self):
        self.mgr.save("dup", "user", "first")
        with pytest.raises(ValueError, match="already exists"):
            self.mgr.save("dup", "user", "second")

    def test_update_content(self):
        self.mgr.save("upd", "user", "old content", "desc")
        self.mgr.update("upd", content="new content")
        file_path = self.mgr.memory_dir / "upd.md"
        assert "new content" in file_path.read_text()
        assert "old content" not in file_path.read_text()

    def test_update_description_syncs_index(self):
        self.mgr.save("upd2", "project", "content", "old desc")
        self.mgr.update("upd2", description="new desc")
        index = self.mgr.get_index()
        assert "new desc" in index
        assert "old desc" not in index

    def test_update_nonexistent_raises(self):
        with pytest.raises(ValueError, match="not found"):
            self.mgr.update("nope", content="x")

    def test_update_at_least_one_param(self):
        self.mgr.save("test", "user", "content")
        with pytest.raises(ValueError, match="content or description"):
            self.mgr.update("test")

    def test_search_by_query(self):
        self.mgr.save("backend", "user", "Go backend developer", "backend bg")
        self.mgr.save("frontend", "user", "React beginner", "frontend weak")
        result = self.mgr.search(query="Go")
        assert "backend" in result
        assert "frontend" not in result

    def test_search_all_when_no_query(self):
        self.mgr.save("m1", "user", "content A")
        self.mgr.save("m2", "project", "content B")
        result = self.mgr.search()
        assert "m1" in result
        assert "m2" in result

    def test_search_filter_by_type(self):
        self.mgr.save("m1", "user", "user memory")
        self.mgr.save("m2", "project", "project memory")
        result = self.mgr.search(type="project")
        assert "m2" in result
        assert "m1" not in result

    def test_delete_removes_file_and_index(self):
        self.mgr.save("del", "user", "to delete")
        self.mgr.delete("del")
        assert not (self.mgr.memory_dir / "del.md").exists()
        assert "del" not in self.mgr.get_index()

    def test_delete_nonexistent_raises(self):
        with pytest.raises(ValueError, match="not found"):
            self.mgr.delete("nope")
