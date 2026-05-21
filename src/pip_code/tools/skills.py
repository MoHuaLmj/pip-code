from langchain_core.tools import tool
from pip_code.context.skills import SkillManager

_manager: SkillManager | None = None


def set_skill_manager(manager: SkillManager) -> None:
    """Set the global SkillManager instance for the tool functions."""
    global _manager  # noqa: PLW0603
    _manager = manager


def _get_manager() -> SkillManager:
    if _manager is None:
        raise RuntimeError("SkillManager not initialized")
    return _manager


def skill_load(name: str) -> str:
    """Load a skill's full instructions. The skill's behavior rules override your default behavior.

    Args:
        name: The skill name to load. E.g., 'brainstorming', 'debugging'.
    """
    mgr = _get_manager()
    try:
        return mgr.load(name)
    except ValueError as e:
        return f"Error: {e}"


def skill_list() -> str:
    """List all available skills with their descriptions."""
    mgr = _get_manager()
    return mgr.get_index()


skill_load_tool = tool(skill_load)
skill_list_tool = tool(skill_list)
