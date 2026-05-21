from pathlib import Path

from pip_code.context.memory import _parse_frontmatter


class SkillManager:
    """Scans a SKILLS/ directory, parses YAML frontmatter from SKILL.md files,
    and provides index, load, and file-listing operations."""

    def __init__(self, skills_dir: Path) -> None:
        self.skills_dir = Path(skills_dir)
        self.skills_dir.mkdir(parents=True, exist_ok=True)
        self._skills: dict[str, dict] = {}
        self._scan()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _scan(self) -> None:
        """Scan the skills directory and populate _skills dict."""
        self._skills.clear()
        for d in sorted(self.skills_dir.iterdir()):
            if not d.is_dir():
                continue
            skill_md = d / "SKILL.md"
            if not skill_md.exists():
                continue
            try:
                raw = skill_md.read_text()
                meta, body = _parse_frontmatter(raw)
                name = meta.get("name", d.name)
                if not isinstance(name, str):
                    name = d.name
                desc = meta.get("description", "")
                if not isinstance(desc, str):
                    desc = str(desc)
                triggers = meta.get("triggers", [])
                if isinstance(triggers, str):
                    triggers = [t.strip() for t in triggers.strip("[]").split(",") if t.strip()]
                self._skills[str(name)] = {
                    "path": d,
                    "meta": meta,
                    "description": desc,
                    "triggers": triggers,
                }
            except Exception:
                continue

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_index(self) -> str:
        """Return a formatted index of all available skills.

        Returns:
            A string listing each skill with its description, or
            "(no skills available)" if no skills are registered.
        """
        self._scan()
        if not self._skills:
            return "(no skills available)"
        lines: list[str] = []
        for name, info in self._skills.items():
            desc = info.get("description", "")
            lines.append(f"- {name}: {desc}")
        return "\n".join(lines)

    def load(self, name: str) -> str:
        """Load the full SKILL.md content for a named skill.

        Args:
            name: The name of the skill.

        Returns:
            The raw text content of the SKILL.md file.

        Raises:
            ValueError: If the skill is not found.
        """
        self._scan()
        if name not in self._skills:
            raise ValueError(f"Skill '{name}' not found")
        skill_md = self._skills[name]["path"] / "SKILL.md"
        return skill_md.read_text()

    def list_files(self, name: str) -> list[str]:
        """List all filenames in a skill's directory.

        Args:
            name: The name of the skill.

        Returns:
            Sorted list of filenames in the skill directory.

        Raises:
            ValueError: If the skill is not found.
        """
        self._scan()
        if name not in self._skills:
            raise ValueError(f"Skill '{name}' not found")
        skill_dir = self._skills[name]["path"]
        return sorted([f.name for f in skill_dir.iterdir() if f.is_file()])

    def read_file(self, name: str, filename: str) -> str:
        """Read the contents of an auxiliary file within a skill's directory.

        Args:
            name: The name of the skill.
            filename: The name of the file to read.

        Returns:
            The text content of the file.

        Raises:
            ValueError: If the skill is not found or the file does not exist.
        """
        self._scan()
        if name not in self._skills:
            raise ValueError(f"Skill '{name}' not found")
        filepath = self._skills[name]["path"] / filename
        if not filepath.exists():
            raise ValueError(f"File '{filename}' not found in skill '{name}'")
        return filepath.read_text()
