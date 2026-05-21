import pytest
import tempfile
from pathlib import Path
from pip_code.context.memory import MemoryManager
from pip_code.tools.memory import (
    set_memory_manager,
    memory_save_tool,
    memory_update_tool,
    memory_search_tool,
    memory_delete_tool,
)


class TestMemoryTools:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.mgr = MemoryManager(self.tmp / "memory")
        set_memory_manager(self.mgr)

    def test_save_tool(self):
        result = memory_save_tool.invoke({
            "name": "test", "type": "user", "content": "body text", "description": "desc"
        })
        assert "test" in result
        assert "test" in self.mgr.get_index()

    def test_save_duplicate(self):
        memory_save_tool.invoke({"name": "dup", "type": "user", "content": "x"})
        result = memory_save_tool.invoke({"name": "dup", "type": "user", "content": "y"})
        assert "already exists" in result.lower()

    def test_update_tool(self):
        self.mgr.save("upd", "user", "old content", "old desc")
        result = memory_update_tool.invoke({
            "name": "upd", "content": "new content"
        })
        assert "updated" in result.lower()
        file_content = (self.mgr.memory_dir / "upd.md").read_text()
        assert "new content" in file_content

    def test_update_nonexistent(self):
        result = memory_update_tool.invoke({"name": "nope", "content": "x"})
        assert "not found" in result.lower()

    def test_search_tool(self):
        self.mgr.save("m1", "user", "Go backend dev")
        self.mgr.save("m2", "project", "compliance requirement")
        result = memory_search_tool.invoke({"query": "backend"})
        assert "m1" in result
        assert "m2" not in result

    def test_search_all(self):
        self.mgr.save("m1", "user", "A")
        self.mgr.save("m2", "project", "B")
        result = memory_search_tool.invoke({})
        assert "m1" in result
        assert "m2" in result

    def test_delete_tool(self):
        self.mgr.save("del", "user", "to delete")
        result = memory_delete_tool.invoke({"name": "del"})
        assert "deleted" in result.lower()
        assert "del" not in self.mgr.get_index()
