from pathlib import Path
import fnmatch
import re
from langchain_core.tools import tool
from pip_code.tools.path_guard import guard_path

IGNORE_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv"}


def _should_ignore(filepath: Path, root: Path) -> bool:
    parts = filepath.relative_to(root).parts
    for p in parts:
        if p in IGNORE_DIRS or (p.startswith(".") and p not in (".", "..")):
            return True
    return False


def grep(
    pattern: str,
    path: str = ".",
    include: str = "*",
    regex: bool = False,
    ignore_case: bool = False,
    context: int = 0,
) -> str:
    """Search for a pattern in files within a directory.

    Args:
        pattern: Text to search for; treated as a regular expression when regex=True.
        path: Directory or file to search in.
        include: Glob pattern filter for files (e.g., "*.py").
        regex: Match pattern as a regular expression instead of literal text.
        ignore_case: Case-insensitive matching.
        context: Number of context lines to show around each match.
    """
    root, denied = guard_path(path)
    if denied:
        return denied
    assert root is not None
    if not root.exists():
        return f"Error: path not found: {path}"
    try:
        compiled = re.compile(
            pattern if regex else re.escape(pattern),
            re.IGNORECASE if ignore_case else 0,
        )
    except re.error as e:
        return f"Error: invalid regex: {e}"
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
            lines = f.read_text().split("\n")
        except (UnicodeDecodeError, PermissionError):
            continue
        matched: set[int] = set()
        shown: set[int] = set()
        truncated = False
        for i, line in enumerate(lines):
            if compiled.search(line):
                matched.add(i)
                for j in range(max(0, i - context), min(len(lines), i + context + 1)):
                    shown.add(j)
                match_count += 1
                if match_count >= 200:
                    truncated = True
                    break
        prev = -2
        for j in sorted(shown):
            if prev >= 0 and j > prev + 1:
                results.append("--")
            marker = ":" if j in matched else "-"
            results.append(f"{f.relative_to(root)}:{j + 1}{marker} {lines[j].strip()[:200]}")
            prev = j
        if truncated:
            results.append("... (truncated at 200 matches)")
            break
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
