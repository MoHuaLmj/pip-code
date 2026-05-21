import pytest
import tempfile
from pathlib import Path
from pip_code.context.skills import SkillManager
from pip_code.tools.skills import (
    set_skill_manager,
    skill_load_tool,
    skill_list_tool,
)


def _make_skill(parent: Path, name: str, desc: str = "Test"):
    d = parent / name
    d.mkdir()
    (d / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {desc}\n---\n\n# {name}\nSkill body.\n"
    )


class TestSkillTools:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.skills_dir = self.tmp / "SKILLS"
        self.skills_dir.mkdir()
        _make_skill(self.skills_dir, "brainstorming", "design discussions")
        _make_skill(self.skills_dir, "debugging", "systematic debugging")
        self.mgr = SkillManager(self.skills_dir)
        set_skill_manager(self.mgr)

    def test_skill_list_shows_all(self):
        result = skill_list_tool.invoke({})
        assert "brainstorming" in result
        assert "design discussions" in result
        assert "debugging" in result

    def test_skill_load_returns_content(self):
        result = skill_load_tool.invoke({"name": "brainstorming"})
        assert "Skill body" in result

    def test_skill_load_nonexistent(self):
        result = skill_load_tool.invoke({"name": "nope"})
        assert "not found" in result.lower()
