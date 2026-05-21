import re
from pathlib import Path
from typing import Optional


_VALID_NAME = re.compile(r"^[a-z0-9]([a-z0-9-]*[a-z0-9])?$")
_VALID_TYPES = {"user", "project", "feedback"}
_INDEX_FILE = "MEMORY.md"


def _parse_frontmatter(text: str) -> tuple[dict[str, object], str]:
    """Parse YAML-like frontmatter from a markdown file.

    Returns (metadata_dict, body_string).
    """
    if not text.startswith("---"):
        return {}, text

    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, text

    frontmatter_str = parts[1]
    body = parts[2].strip() if len(parts) > 2 else ""

    metadata: dict[str, object] = {}
    current_key: Optional[str] = None

    for line in frontmatter_str.splitlines():
        # Handle indented sub-keys (e.g. metadata:\n  type: user)
        if line.startswith("  ") or line.startswith("\t"):
            stripped = line.strip()
            if current_key and ":" in stripped:
                sub_key, _, sub_val = stripped.partition(":")
                if current_key not in metadata:
                    metadata[current_key] = {}
                sub_map = metadata[current_key]
                if isinstance(sub_map, dict):
                    sub_map[sub_key.strip()] = sub_val.strip()
            continue

        current_key = None
        if ":" in line:
            key, _, val = line.partition(":")
            current_key = key.strip()
            stripped_val = val.strip()
            metadata[current_key] = {} if stripped_val == "" else stripped_val

    return metadata, body


def _build_frontmatter(
    name: str,
    mem_type: str,
    description: str = "",
) -> str:
    """Build YAML frontmatter string for a memory file."""
    lines = ["---"]
    lines.append(f"name: {name}")
    if description:
        lines.append(f"description: {description}")
    lines.append("metadata:")
    lines.append(f"  type: {mem_type}")
    lines.append("---")
    lines.append("")
    return "\n".join(lines)


def _read_or_empty(path: Path) -> str:
    """Read a file or return empty string if it doesn't exist."""
    if path.exists():
        return path.read_text(encoding="utf-8")
    return ""


class MemoryManager:
    """Manages Markdown+YAML memory file storage with a flat directory structure.

    Each memory is stored as a .md file with YAML frontmatter.
    An MEMORY.md index tracks all memories with name and description.
    """

    def __init__(self, memory_dir: Path) -> None:
        self.memory_dir = Path(memory_dir)
        self.memory_dir.mkdir(parents=True, exist_ok=True)

        index_path = self.memory_dir / _INDEX_FILE
        if not index_path.exists():
            index_path.write_text("", encoding="utf-8")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _index_path(self) -> Path:
        return self.memory_dir / _INDEX_FILE

    def _file_path(self, name: str) -> Path:
        return (self.memory_dir / name).with_suffix(".md")

    def _validate_name(self, name: str) -> None:
        if not _VALID_NAME.match(name):
            raise ValueError(
                f"Invalid name {name!r}: must match lowercase letters, digits, hyphens"
            )

    def _validate_type(self, mem_type: str) -> None:
        if mem_type not in _VALID_TYPES:
            raise ValueError(
                f"Invalid type {mem_type!r}: must be one of {', '.join(sorted(_VALID_TYPES))}"
            )

    def _exists(self, name: str) -> bool:
        return self._file_path(name).exists()

    def _index_entries(self) -> list[dict[str, str]]:
        """Parse MEMORY.md and return list of {name, description} dicts."""
        content = _read_or_empty(self._index_path())
        entries: list[dict[str, str]] = []
        for line in content.splitlines():
            # Match: - [name](name.md) — description
            m = re.match(r"- \[(.+?)\]\(.+?\.md\)\s*[—\-]\s*(.*)", line)
            if m:
                entries.append({"name": m.group(1), "description": m.group(2).strip()})
            else:
                # Fallback: try matching without description
                m2 = re.match(r"- \[(.+?)\]\(.+?\.md\)\s*$", line)
                if m2:
                    entries.append({"name": m2.group(1), "description": ""})
        return entries

    def _rebuild_index(self) -> str:
        """Rebuild MEMORY.md content from the current index entries."""
        entries = self._index_entries()
        lines: list[str] = []
        for e in entries:
            desc = e["description"]
            if desc:
                lines.append(f"- [{e['name']}]({e['name']}.md) — {desc}")
            else:
                lines.append(f"- [{e['name']}]({e['name']}.md)")
        return "\n".join(lines) + ("\n" if lines else "")

    def _write_index(self, content: str) -> None:
        self._index_path().write_text(content, encoding="utf-8")

    def _add_index_entry(self, name: str, description: str) -> None:
        content = _read_or_empty(self._index_path())
        desc = f" — {description}" if description else ""
        entry = f"- [{name}]({name}.md){desc}\n"
        self._write_index(content + entry)

    def _remove_index_entry(self, name: str) -> None:
        entries = self._index_entries()
        entries = [e for e in entries if e["name"] != name]
        lines: list[str] = []
        for e in entries:
            desc = e["description"]
            if desc:
                lines.append(f"- [{e['name']}]({e['name']}.md) — {desc}")
            else:
                lines.append(f"- [{e['name']}]({e['name']}.md)")
        self._write_index("\n".join(lines) + ("\n" if lines else ""))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_index(self) -> str:
        """Return the MEMORY.md index content."""
        return _read_or_empty(self._index_path())

    def save(
        self,
        name: str,
        mem_type: str,
        content: str,
        description: Optional[str] = None,
    ) -> None:
        """Create a new memory file and register it in the index.

        Args:
            name: Unique memory name (lowercase letters, digits, hyphens).
            mem_type: One of 'user', 'project', 'feedback'.
            content: Body content of the memory.
            description: Optional short description shown in the index.

        Raises:
            ValueError: If the name is invalid, the type is invalid,
                        or a memory with this name already exists.
        """
        self._validate_name(name)
        self._validate_type(mem_type)

        if self._exists(name):
            raise ValueError(f"Memory {name!r} already exists")

        desc = description or ""
        frontmatter = _build_frontmatter(name, mem_type, desc)
        full_content = frontmatter + content + "\n"
        self._file_path(name).write_text(full_content, encoding="utf-8")
        self._add_index_entry(name, desc)

    def update(
        self,
        name: str,
        content: Optional[str] = None,
        description: Optional[str] = None,
    ) -> None:
        """Update an existing memory's content and/or description.

        Args:
            name: Name of the memory to update.
            content: New body content (replaces existing body).
            description: New description (updates both the file frontmatter
                         and the MEMORY.md index).

        Raises:
            ValueError: If the memory is not found, or neither content
                        nor description is provided.
        """
        if not self._exists(name):
            raise ValueError(f"Memory {name!r} not found")

        if content is None and description is None:
            raise ValueError("Must provide content or description to update")

        file_path = self._file_path(name)
        raw = _read_or_empty(file_path)
        metadata, body = _parse_frontmatter(raw)

        if content is not None:
            body = content

        if description is not None:
            metadata["description"] = description

        mem_type = ""
        if isinstance(metadata.get("metadata"), dict):
            mem_type = metadata["metadata"].get("type", "")  # type: ignore[union-attr]

        new_desc = metadata.get("description", "")
        if isinstance(new_desc, str):
            desc_str = new_desc
        else:
            desc_str = str(new_desc)

        frontmatter = _build_frontmatter(name, mem_type, desc_str)
        full_content = frontmatter + body + "\n"
        file_path.write_text(full_content, encoding="utf-8")

        # Sync index if description changed
        if description is not None:
            self._remove_index_entry(name)
            self._add_index_entry(name, desc_str)

    def search(
        self,
        query: Optional[str] = None,
        type: Optional[str] = None,  # noqa: A002
    ) -> str:
        """Search memories by query and/or type.

        Without a query, lists all memories with name, type, and description.
        With a query, matches against filename and body content.

        Args:
            query: Optional text to search in filename and body.
            type: Optional memory type filter ('user', 'project', 'feedback').

        Returns:
            Formatted string of matching memories.
        """
        results: list[dict[str, str]] = []

        for child in sorted(self.memory_dir.iterdir()):
            if child.name == _INDEX_FILE or child.suffix != ".md":
                continue

            raw = _read_or_empty(child)
            metadata, body = _parse_frontmatter(raw)

            name = child.stem
            mem_type = ""
            if isinstance(metadata.get("metadata"), dict):
                mem_type = metadata["metadata"].get("type", "")  # type: ignore[union-attr]

            description = metadata.get("description", "")
            if isinstance(description, str):
                desc_str = description
            else:
                desc_str = str(description)

            # Filter by type
            if type is not None and mem_type != type:
                continue

            # Filter by query
            if query is not None:
                query_lower = query.lower()
                name_match = query_lower in name.lower()
                body_match = query_lower in body.lower()
                if not name_match and not body_match:
                    continue

            results.append({"name": name, "type": mem_type, "description": desc_str})

        if not results:
            return ""

        max_name = max(len(r["name"]) for r in results)
        lines: list[str] = []
        for r in results:
            desc = f" — {r['description']}" if r["description"] else ""
            lines.append(f"- {r['name']:<{max_name}}  [{r['type']}]{desc}")
        return "\n".join(lines) + "\n"

    def delete(self, name: str) -> None:
        """Delete a memory file and remove its index entry.

        Args:
            name: Name of the memory to delete.

        Raises:
            ValueError: If the memory is not found.
        """
        if not self._exists(name):
            raise ValueError(f"Memory {name!r} not found")

        self._file_path(name).unlink()
        self._remove_index_entry(name)
