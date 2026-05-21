import pytest
import tempfile
from pathlib import Path
from pip_code.context.skills import SkillManager


def _make_skill_dir(parent: Path, name: str, description: str = "Test skill"):
    d = parent / name
    d.mkdir()
    (d / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\ntriggers: [test]\n---\n\n"
        f"# {name}\n\nThis is the skill content for {name}.\n"
    )
    return d


class TestSkillManager:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.skills_dir = self.tmp / "SKILLS"
        self.skills_dir.mkdir()
        self.mgr = SkillManager(self.skills_dir)

    def test_empty_dir_returns_empty_index(self):
        assert self.mgr.get_index() == "(no skills available)"

    def test_get_index_lists_all_skills(self):
        _make_skill_dir(self.skills_dir, "brainstorming", "design discussions")
        _make_skill_dir(self.skills_dir, "debugging", "systematic debugging")
        index = self.mgr.get_index()
        assert "brainstorming" in index
        assert "design discussions" in index
        assert "debugging" in index
        assert "systematic debugging" in index

    def test_load_returns_full_content(self):
        _make_skill_dir(self.skills_dir, "brainstorming", "design discussions")
        content = self.mgr.load("brainstorming")
        assert "brainstorming" in content
        assert "skill content" in content

    def test_load_nonexistent_raises(self):
        with pytest.raises(ValueError, match="not found"):
            self.mgr.load("nonexistent")

    def test_list_files_in_skill_dir(self):
        d = _make_skill_dir(self.skills_dir, "debugging")
        (d / "helper.py").write_text("print('hello')")
        files = self.mgr.list_files("debugging")
        assert "SKILL.md" in files
        assert "helper.py" in files

    def test_read_auxiliary_file(self):
        d = _make_skill_dir(self.skills_dir, "debugging")
        (d / "helper.py").write_text("print('hello')")
        content = self.mgr.read_file("debugging", "helper.py")
        assert content == "print('hello')"

    def test_skills_without_skill_md_are_ignored(self):
        d = self.skills_dir / "incomplete"
        d.mkdir()
        assert "incomplete" not in self.mgr.get_index()
