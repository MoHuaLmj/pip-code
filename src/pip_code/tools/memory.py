from typing import Optional
from langchain_core.tools import tool
from pip_code.context.memory import MemoryManager

_manager: Optional[MemoryManager] = None


def set_memory_manager(manager: MemoryManager) -> None:
    """Set the global MemoryManager instance for the tool functions."""
    global _manager  # noqa: PLW0603
    _manager = manager


def _get_manager() -> MemoryManager:
    if _manager is None:
        raise RuntimeError("MemoryManager not initialized. Call set_memory_manager() first.")
    return _manager


def memory_save(
    name: str,
    type: str,  # noqa: A002
    content: str,
    description: Optional[str] = None,
) -> str:
    """Save a new memory entry.

    Args:
        name: Unique memory name (lowercase letters, digits, hyphens).
        type: Memory type ('user', 'project', or 'feedback').
        content: Body content of the memory.
        description: Optional short description shown in the index.
    """
    mgr = _get_manager()
    try:
        mgr.save(name, type, content, description)
        return f"Memory saved: {name} ({type})"
    except ValueError as e:
        return str(e)


def memory_update(
    name: str,
    content: Optional[str] = None,
    description: Optional[str] = None,
) -> str:
    """Update an existing memory's content and/or description.

    Args:
        name: Name of the memory to update.
        content: New body content (replaces existing body).
        description: New description (updates both the file frontmatter
                     and the MEMORY.md index).
    """
    mgr = _get_manager()
    try:
        mgr.update(name, content, description)
        return f"Memory {name} updated"
    except ValueError as e:
        return str(e)


def memory_search(
    query: Optional[str] = None,
    type: Optional[str] = None,  # noqa: A002
) -> str:
    """Search or list memories by query and/or type.

    Without a query, lists all memories with name, type, and description.
    With a query, matches against filename and body content.

    Args:
        query: Optional text to search in filename and body.
        type: Optional memory type filter ('user', 'project', 'feedback').
    """
    mgr = _get_manager()
    try:
        result = mgr.search(query, type)
        if not result:
            return "No memories found."
        return result
    except ValueError as e:
        return str(e)


def memory_delete(name: str) -> str:
    """Delete a memory by name.

    Args:
        name: Name of the memory to delete.
    """
    mgr = _get_manager()
    try:
        mgr.delete(name)
        return f"Memory deleted: {name}"
    except ValueError as e:
        return str(e)


memory_save_tool = tool(memory_save)
memory_update_tool = tool(memory_update)
memory_search_tool = tool(memory_search)
memory_delete_tool = tool(memory_delete)
