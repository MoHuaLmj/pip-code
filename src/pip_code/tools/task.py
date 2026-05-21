import sqlite3
import uuid
import time
from contextvars import ContextVar
from pathlib import Path
from langchain_core.tools import tool

_current_thread_id: ContextVar[str] = ContextVar("current_thread_id", default="")

STATUS_ORDER = {"in_progress": 0, "pending": 1, "completed": 2, "deleted": 3}
STATUS_MARKS = {
    "pending": "   ",
    "in_progress": "▶  ",
    "completed": "✓  ",
    "deleted": "✗  ",
}


class TaskManager:
    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    description TEXT DEFAULT '',
                    status TEXT DEFAULT 'pending',
                    created_at REAL NOT NULL
                )
            """)

    def set_thread_id(self, thread_id: str):
        _current_thread_id.set(thread_id)

    def create(self, subject: str, description: str = "") -> str:
        tid = str(uuid.uuid4())[:8]
        now = time.time()
        thread_id = _current_thread_id.get()
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.execute(
                "INSERT INTO tasks (id, thread_id, subject, description, status, created_at) "
                "VALUES (?, ?, ?, ?, 'pending', ?)",
                (tid, thread_id, subject, description, now),
            )
        return tid

    def update(self, task_id: str, status: str | None = None, subject: str | None = None) -> bool:
        thread_id = _current_thread_id.get()
        sets = []
        params = []
        if status is not None:
            if status not in ("pending", "in_progress", "completed", "deleted"):
                return False
            sets.append("status = ?")
            params.append(status)
        if subject is not None:
            sets.append("subject = ?")
            params.append(subject)
        if not sets:
            return False
        params.extend([task_id, thread_id])
        with sqlite3.connect(str(self.db_path)) as conn:
            cur = conn.execute(
                f"UPDATE tasks SET {', '.join(sets)} WHERE id = ? AND thread_id = ?",
                params,
            )
            return cur.rowcount > 0

    def get_all(self, include_deleted: bool = False) -> list[dict]:
        thread_id = _current_thread_id.get()
        with sqlite3.connect(str(self.db_path)) as conn:
            if include_deleted:
                rows = conn.execute(
                    "SELECT id, subject, description, status FROM tasks "
                    "WHERE thread_id = ? ORDER BY created_at",
                    (thread_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, subject, description, status FROM tasks "
                    "WHERE thread_id = ? AND status != 'deleted' ORDER BY created_at",
                    (thread_id,),
                ).fetchall()
        return [
            {"id": r[0], "subject": r[1], "description": r[2], "status": r[3]}
            for r in rows
        ]


# Module-level instance, set by main.py
_manager: TaskManager | None = None


def set_task_manager(manager: TaskManager):
    global _manager
    _manager = manager


def _get_manager() -> TaskManager:
    if _manager is None:
        raise RuntimeError("TaskManager not initialized")
    return _manager


@tool("task_create")
def task_create_tool(subject: str, description: str = "") -> str:
    """Create a task for tracking complex multi-step work. Use before starting a new piece of work.

    Args:
        subject: Brief task title in imperative form (e.g., 'Refactor auth module').
        description: Optional longer description of what needs to be done.
    """
    mgr = _get_manager()
    task_id = mgr.create(subject, description)
    return f"Task created: [{task_id}] {subject}"


@tool("task_update")
def task_update_tool(task_id: str, status: str | None = None, subject: str | None = None) -> str:
    """Update a task's status or title. Mark in_progress before starting work, completed when done.

    Args:
        task_id: The task ID returned by task_create.
        status: New status. One of: pending, in_progress, completed, deleted.
        subject: Optional new title for the task.
    """
    mgr = _get_manager()
    ok = mgr.update(task_id, status=status, subject=subject)
    if not ok:
        return f"Error: unable to update task {task_id}. Check that the task exists and status is valid."
    parts = [f"Task [{task_id}]"]
    if status:
        parts.append(f"→ {status}")
    if subject:
        parts.append(f" renamed to '{subject}'")
    return " ".join(parts)


@tool("task_list")
def task_list_tool(include_deleted: bool = False) -> str:
    """List all tasks for the current session, grouped by status.

    Args:
        include_deleted: If True, also show deleted tasks. Default False.
    """
    mgr = _get_manager()
    tasks = mgr.get_all(include_deleted=include_deleted)
    if not tasks:
        return "(no tasks)"

    tasks.sort(key=lambda t: (STATUS_ORDER.get(t["status"], 99), t["id"]))

    lines = []
    for t in tasks:
        mark = STATUS_MARKS.get(t["status"], "?  ")
        lines.append(f"  {mark}[{t['id']}] [{t['status']}] {t['subject']}")

    # Summary
    counts = {}
    for t in tasks:
        counts[t["status"]] = counts.get(t["status"], 0) + 1
    summary = ", ".join(f"{c} {s}" for s, c in sorted(counts.items()))
    lines.append(f"  --- {summary} ---")
    return "\n".join(lines)
