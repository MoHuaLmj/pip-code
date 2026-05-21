import datetime
from pathlib import Path


def write_compression_snapshot(
    snapshot_dir: Path,
    l0_messages: list,
    l1_messages: list,
) -> Path:
    """Write discarded L0 and L1 messages to a snapshot file."""
    snapshot_dir = Path(snapshot_dir)
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d-%H%M%S")
    path = snapshot_dir / f"{timestamp}.md"

    lines = [f"# Compression Snapshot — {timestamp}", ""]

    if l0_messages:
        lines.append("## L0 (trimmed tool outputs)")
        lines.append("")
        for i, msg in enumerate(l0_messages):
            tool_name = getattr(msg, "name", "unknown")
            lines.append(f"### [{i}] {tool_name}")
            lines.append("```")
            content = msg.content or ""
            lines.append(content[:5000])
            if len(content) > 5000:
                lines.append(f"... ({len(content) - 5000} more chars)")
            lines.append("```")
            lines.append("")

    if l1_messages:
        lines.append("## L1 (summarized context)")
        lines.append("")
        for i, msg in enumerate(l1_messages):
            tool_name = getattr(msg, "name", "unknown")
            lines.append(f"### [{i}] {tool_name}")
            lines.append("```")
            content = msg.content or ""
            lines.append(content[:3000])
            if len(content) > 3000:
                lines.append(f"... ({len(content) - 3000} more chars)")
            lines.append("```")
            lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def read_compression_snapshot(path: Path) -> str:
    """Read a snapshot file and return its content."""
    return path.read_text(encoding="utf-8") if path.exists() else ""
