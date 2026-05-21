import pytest
from pathlib import Path
from pip_code.session.checkpoint import create_checkpointer


class TestCreateCheckpointer:
    def test_creates_sqlite_checkpointer(self, tmp_path):
        db_path = tmp_path / "sessions.db"
        cp = create_checkpointer(db_path)
        assert cp is not None
        assert db_path.exists()

    def test_creates_parent_directory(self, tmp_path):
        db_path = tmp_path / "sub" / "dir" / "sessions.db"
        cp = create_checkpointer(db_path)
        assert db_path.exists()
