from pathlib import Path
import fnmatch
from langchain_core.tools import tool
from pip_code.tools.path_guard import guard_path

IGNORE_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv"}


def _should_ignore(filepath: Path, root: Path) -> bool:
    parts = filepath.relative_to(root).parts
    for p in parts:
        if p in IGNORE_DIRS or (p.startswith(".") and p not in (".", "..")):
            return True
    return False


def grep(pattern: str, path: str = ".", include: str = "*") -> str:
    """Search for a pattern in files within a directory.

    Args:
        pattern: String to search for (literal match, not regex).
        path: Directory or file to search in.
        include: Glob pattern filter for files (e.g., "*.py").
    """
    root, denied = guard_path(path)
    if denied:
        return denied
    assert root is not None
    if not root.exists():
        return f"Error: path not found: {path}"
    files = [root] if root.is_file() else sorted(root.rglob("*"))
    results = []
    match_count = 0
    for f in files:
        if not f.is_file():
            continue
        if _should_ignore(f, root):
            continue
        if not fnmatch.fnmatch(f.name, include):
            continue
        try:
            for i, line in enumerate(f.read_text().split("\n"), 1):
                if pattern in line:
                    results.append(f"{f.relative_to(root)}:{i}: {line.strip()}")
                    match_count += 1
                    if match_count >= 200:
                        results.append("... (truncated at 200 matches)")
                        return "\n".join(results)
        except (UnicodeDecodeError, PermissionError):
            continue
    if not results:
        return f"No matches found for '{pattern}' in {path}"
    return "\n".join(results)


def glob(pattern: str, path: str = ".") -> str:
    """Find files matching a glob pattern.

    Args:
        pattern: Glob pattern (e.g., "*.py", "src/**/*.ts").
        path: Base directory to search from.
    """
    root, denied = guard_path(path)
    if denied:
        return denied
    assert root is not None
    if not root.exists():
        return f"Error: path not found: {path}"
    matches = []
    for f in sorted(root.rglob(pattern)):
        if f.is_file() and not _should_ignore(f, root):
            matches.append(str(f.relative_to(root)))
            if len(matches) >= 200:
                matches.append("... (truncated at 200)")
                break
    if not matches:
        return f"No matches found for '{pattern}' in {path}"
    return "\n".join(matches)


grep_tool = tool(grep)
glob_tool = tool(glob)
