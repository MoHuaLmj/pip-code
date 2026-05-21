import pytest
from pip_code.session.manager import SessionManager


class TestSessionManager:
    def test_create_thread_id(self, tmp_path):
        mgr = SessionManager(tmp_path)
        tid = mgr.create_thread(first_prompt="test prompt")
        assert isinstance(tid, str)
        assert len(tid) > 0

    def test_list_sessions(self, tmp_path):
        mgr = SessionManager(tmp_path)
        tid = mgr.create_thread(first_prompt="hello")
        sessions = mgr.list_sessions()
        assert any(s["thread_id"] == tid for s in sessions)

    def test_first_prompt_stored(self, tmp_path):
        mgr = SessionManager(tmp_path)
        tid = mgr.create_thread(first_prompt="my first prompt")
        sessions = mgr.list_sessions()
        s = next(s for s in sessions if s["thread_id"] == tid)
        assert "my first prompt" in s["first_prompt"]

    def test_message_count(self, tmp_path):
        mgr = SessionManager(tmp_path)
        tid = mgr.create_thread()
        mgr.increment_message_count(tid)
        mgr.increment_message_count(tid)
        sessions = mgr.list_sessions()
        s = next(s for s in sessions if s["thread_id"] == tid)
        assert s["message_count"] == 2

    def test_get_thread_id_by_index(self, tmp_path):
        mgr = SessionManager(tmp_path)
        tid1 = mgr.create_thread(first_prompt="first")
        tid2 = mgr.create_thread(first_prompt="second")
        # list_sessions is ordered by last_used_at DESC, so tid2 is #1
        assert mgr.get_thread_id_by_index(1) == tid2
        assert mgr.get_thread_id_by_index(2) == tid1
        assert mgr.get_thread_id_by_index(99) is None

    def test_cleanup_old_sessions(self, tmp_path):
        mgr = SessionManager(tmp_path, max_age_days=0)
        tid = mgr.create_thread()
        mgr.cleanup()
        sessions = mgr.list_sessions()
        assert not any(s["thread_id"] == tid for s in sessions)

    def test_format_session_list(self, tmp_path):
        mgr = SessionManager(tmp_path)
        mgr.create_thread(first_prompt="test prompt")
        mgr.increment_message_count(mgr.list_sessions()[0]["thread_id"])
        output = mgr.format_session_list()
        assert "test prompt" in output
        assert "#1" in output
