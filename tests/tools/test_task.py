import pytest
import tempfile
from pathlib import Path
from pip_code.tools.task import TaskManager, set_task_manager, task_create_tool, task_update_tool, task_list_tool


class TestTaskManager:
    @pytest.fixture(autouse=True)
    def setup(self, monkeypatch):
        self.tmp = tempfile.mkdtemp()
        self.mgr = TaskManager(Path(self.tmp) / "tasks.db")
        set_task_manager(self.mgr)
        self.mgr.set_thread_id("test-thread")
        yield
        self.mgr.set_thread_id("")

    def test_create_and_list(self):
        tid1 = self.mgr.create("Write tests")
        tid2 = self.mgr.create("Refactor module")
        tasks = self.mgr.get_all()
        assert len(tasks) == 2
        assert tasks[0]["subject"] == "Write tests"
        assert tasks[0]["status"] == "pending"

    def test_update_status(self):
        tid = self.mgr.create("Do something")
        assert self.mgr.update(tid, status="in_progress")
        tasks = self.mgr.get_all()
        assert tasks[0]["status"] == "in_progress"

    def test_update_nonexistent_task(self):
        assert not self.mgr.update("no-such-id", status="completed")

    def test_update_invalid_status(self):
        tid = self.mgr.create("Task")
        assert not self.mgr.update(tid, status="invalid")

    def test_deleted_tasks_hidden_by_default(self):
        tid = self.mgr.create("Will delete")
        self.mgr.update(tid, status="deleted")
        assert len(self.mgr.get_all()) == 0
        assert len(self.mgr.get_all(include_deleted=True)) == 1

    def test_thread_isolation(self):
        self.mgr.create("Thread A task")
        self.mgr.set_thread_id("other-thread")
        self.mgr.create("Thread B task")
        assert len(self.mgr.get_all()) == 1
        assert self.mgr.get_all()[0]["subject"] == "Thread B task"

    def test_create_with_description(self):
        tid = self.mgr.create("Task with desc", "Long description here")
        tasks = self.mgr.get_all()
        assert tasks[0]["description"] == "Long description here"


class TestTaskTools:
    @pytest.fixture(autouse=True)
    def setup(self, monkeypatch):
        self.tmp = tempfile.mkdtemp()
        self.mgr = TaskManager(Path(self.tmp) / "tasks.db")
        set_task_manager(self.mgr)
        self.mgr.set_thread_id("test-thread")
        yield
        self.mgr.set_thread_id("")

    def test_task_create_tool(self):
        result = task_create_tool.invoke({"subject": "Test subject"})
        assert "Test subject" in result
        tasks = self.mgr.get_all()
        assert len(tasks) == 1

    def test_task_create_with_description(self):
        result = task_create_tool.invoke({"subject": "Task", "description": "Details"})
        assert "Task" in result
        tasks = self.mgr.get_all()
        assert tasks[0]["description"] == "Details"

    def test_task_update_tool(self):
        tid = self.mgr.create("Update me")
        result = task_update_tool.invoke({"task_id": tid, "status": "in_progress"})
        assert "in_progress" in result
        tasks = self.mgr.get_all()
        assert tasks[0]["status"] == "in_progress"

    def test_task_update_bad_id(self):
        result = task_update_tool.invoke({"task_id": "bad-id", "status": "completed"})
        assert "Error" in result

    def test_task_list_tool_empty(self):
        result = task_list_tool.invoke({})
        assert "no tasks" in result

    def test_task_list_tool_with_items(self):
        self.mgr.create("Task A")
        self.mgr.create("Task B")
        tid3 = self.mgr.create("Task C")
        self.mgr.update(tid3, status="completed")
        result = task_list_tool.invoke({})
        assert "Task A" in result
        assert "Task B" in result
        assert "Task C" in result
        assert "completed" in result
        assert "pending" in result
