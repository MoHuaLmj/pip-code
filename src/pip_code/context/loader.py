from pathlib import Path

IGNORE_DIRS = {
    ".git",
    "__pycache__",
    "node_modules",
    ".venv",
    "venv",
    ".tox",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "dist",
    "build",
}


def load_pip_md(project_root: Path) -> str:
    pip_md = project_root / "PIP.md"
    if pip_md.exists():
        return pip_md.read_text().strip()
    return ""


def generate_directory_tree(
    project_root: Path, max_depth: int = 5, max_entries: int = 200
) -> str:
    entries = []

    def _walk(dir_path: Path, depth: int, prefix: str = "") -> None:
        if depth > max_depth or len(entries) >= max_entries:
            return
        try:
            items = sorted(dir_path.iterdir())
        except PermissionError:
            return
        dirs = [
            p
            for p in items
            if p.is_dir()
            and p.name not in IGNORE_DIRS
            and not p.name.startswith(".")
        ]
        files = [
            p
            for p in items
            if p.is_file() and not p.name.startswith(".")
        ]
        for i, d in enumerate(dirs):
            is_last = (i == len(dirs) - 1) and not files
            connector = "└── " if is_last else "├── "
            entries.append(f"{prefix}{connector}{d.name}/")
            if len(entries) >= max_entries:
                return
            _walk(d, depth + 1, prefix + ("    " if is_last else "│   "))
        for i, f in enumerate(files):
            is_last = i == len(files) - 1
            connector = "└── " if is_last else "├── "
            entries.append(f"{prefix}{connector}{f.name}")
            if len(entries) >= max_entries:
                entries.append(f"{prefix}...")
                return

    entries.append(f"{project_root.name}/")
    _walk(project_root, 1)
    if len(entries) >= max_entries:
        entries.append("... (truncated)")
    return "\n".join(entries)
