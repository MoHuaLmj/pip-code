from pathlib import Path
from langchain_core.tools import tool
from pip_code.tools.path_guard import guard_path


def read_file(file_path: str, offset: int = 0, limit: int | None = None) -> str:
    """Read a file from the filesystem. Returns content with line numbers (cat -n format).

    Args:
        file_path: Absolute or relative path to the file.
        offset: Line number to start reading from (1-indexed). 0 means start from the beginning.
        limit: Maximum number of lines to read.
    """
    path, denied = guard_path(file_path)
    if denied:
        return denied
    assert path is not None
    if not path.exists():
        return f"Error: file not found: {file_path}"
    if not path.is_file():
        return f"Error: path is not a file: {file_path}"
    try:
        content = path.read_text()
    except Exception as e:
        return f"Error reading file {file_path}: {e}"
    lines = content.split("\n")
    # offset is 1-indexed, convert to 0-indexed for slicing
    start = offset - 1 if offset > 0 else 0
    if limit is not None:
        lines = lines[start:start + limit]
    else:
        lines = lines[start:]
    result = []
    line_num = offset if offset > 0 else 1
    for i, line in enumerate(lines):
        result.append(f"{line_num + i:>6}\t{line}")
    return "\n".join(result)


def write_file(file_path: str, content: str) -> str:
    """Create a new file or overwrite an existing file with new content.

    Args:
        file_path: Absolute or relative path to the file.
        content: The full content to write to the file.
    """
    path, denied = guard_path(file_path, write=True)
    if denied:
        return denied
    assert path is not None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        return f"File written successfully: {file_path} ({len(content)} bytes)"
    except Exception as e:
        return f"Error writing file {file_path}: {e}"


def edit_file(file_path: str, old_string: str, new_string: str) -> str:
    """Edit a file by replacing old_string with new_string.
    The old_string must appear exactly once in the file.

    Args:
        file_path: Absolute or relative path to the file.
        old_string: The exact string to find and replace.
        new_string: The string to replace old_string with.
    """
    path, denied = guard_path(file_path, write=True)
    if denied:
        return denied
    assert path is not None
    if not path.exists():
        return f"Error: file not found: {file_path}"
    try:
        content = path.read_text()
    except Exception as e:
        return f"Error reading file {file_path}: {e}"
    count = content.count(old_string)
    if count == 0:
        return f"Error: old_string not found in {file_path}"
    if count > 1:
        return f"Error: old_string is not unique, found {count} times in {file_path}"
    try:
        path.write_text(content.replace(old_string, new_string, 1))
    except Exception as e:
        return f"Error writing file {file_path}: {e}"
    return f"Edit applied successfully to {file_path}"


# Tool-wrapped variants for use with ToolRegistry
read_file_tool = tool(read_file)
write_file_tool = tool(write_file)
edit_file_tool = tool(edit_file)
