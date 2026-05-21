import time
import uuid
import datetime
from pathlib import Path
import sqlite3


def _sanitize(s: str) -> str:
    """Remove lone surrogate characters that arise from partial deletion of multi-byte characters in the terminal."""
    return s.encode("utf-8", errors="surrogatepass").decode("utf-8", errors="replace")


class SessionManager:
    def __init__(self, sessions_dir: Path, max_age_days: int = 30):
        self.sessions_dir = Path(sessions_dir)
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self.max_age_seconds = max_age_days * 86400
        self.db_path = self.sessions_dir / "sessions.db"
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    thread_id TEXT PRIMARY KEY,
                    created_at REAL NOT NULL,
                    last_used_at REAL NOT NULL
                )
            """)
            # Add columns if they don't exist (migration from older schema)
            try:
                conn.execute("ALTER TABLE sessions ADD COLUMN first_prompt TEXT DEFAULT ''")
            except sqlite3.OperationalError:
                pass
            try:
                conn.execute("ALTER TABLE sessions ADD COLUMN message_count INTEGER DEFAULT 0")
            except sqlite3.OperationalError:
                pass

    def create_thread(self, first_prompt: str = "") -> str:
        tid = str(uuid.uuid4())
        now = time.time()
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.execute(
                "INSERT INTO sessions (thread_id, created_at, last_used_at, first_prompt, message_count) "
                "VALUES (?, ?, ?, ?, 0)",
                (tid, now, now, _sanitize(first_prompt)[:200]),
            )
        return tid

    def touch_thread(self, thread_id: str):
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.execute(
                "UPDATE sessions SET last_used_at = ? WHERE thread_id = ?",
                (time.time(), thread_id),
            )

    def set_first_prompt(self, thread_id: str, prompt: str):
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.execute(
                "UPDATE sessions SET first_prompt = ? WHERE thread_id = ? AND first_prompt = ''",
                (_sanitize(prompt)[:200], thread_id),
            )

    def increment_message_count(self, thread_id: str):
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.execute(
                "UPDATE sessions SET message_count = message_count + 1 WHERE thread_id = ?",
                (thread_id,),
            )

    def list_sessions(self) -> list[dict]:
        with sqlite3.connect(str(self.db_path)) as conn:
            rows = conn.execute(
                "SELECT thread_id, created_at, last_used_at, first_prompt, message_count "
                "FROM sessions ORDER BY last_used_at DESC"
            ).fetchall()
        result = []
        for i, r in enumerate(rows):
            created = datetime.datetime.fromtimestamp(r[1]).strftime("%Y-%m-%d %H:%M")
            prompt = r[3][:60] if r[3] else "(no prompt)"
            result.append({
                "index": i + 1,
                "thread_id": r[0],
                "created_at": r[1],
                "last_used_at": r[2],
                "created_str": created,
                "first_prompt": prompt,
                "message_count": r[4],
            })
        return result

    def get_thread_id_by_index(self, index: int) -> str | None:
        sessions = self.list_sessions()
        if 1 <= index <= len(sessions):
            return sessions[index - 1]["thread_id"]
        return None

    def format_session_list(self) -> str:
        sessions = self.list_sessions()
        if not sessions:
            return "(no past sessions)"

        lines = []
        for s in sessions:
            idx = s["index"]
            created = s["created_str"]
            msgs = s["message_count"]
            prompt = s["first_prompt"]
            tid_short = s["thread_id"][:8]
            lines.append(f"  #{idx}  {created}  {msgs:>3}msgs  [{tid_short}]  {prompt}")
        return "\n".join(lines)

    def cleanup(self):
        cutoff = time.time() - self.max_age_seconds
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.execute("DELETE FROM sessions WHERE last_used_at < ?", (cutoff,))
