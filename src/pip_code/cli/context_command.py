"""Token breakdown logic for /context command and per-turn status line."""

import json
from dataclasses import dataclass
from pathlib import Path

from rich.table import Table
from rich.text import Text

from pip_code.context.token_count import count_tokens


@dataclass
class ContextStats:
    """Lightweight context usage snapshot for the status line."""
    total_tokens: int
    context_limit: int
    message_count: int
    usage_pct: float


def get_context_stats(messages: list, context_limit: int) -> ContextStats:
    """Compute context usage stats from a message list."""
    total = sum(count_tokens(m.content or "") for m in messages)
    pct = (total / context_limit * 100) if context_limit > 0 else 0.0
    return ContextStats(
        total_tokens=total,
        context_limit=context_limit,
        message_count=len(messages),
        usage_pct=pct,
    )


def _estimate_tool_schema_tokens(tool) -> int:
    """Estimate tokens consumed by a single tool's JSON Schema."""
    parts = [tool.name, tool.description or ""]
    if hasattr(tool, 'args_schema') and tool.args_schema is not None:
        try:
            parts.append(json.dumps(tool.args_schema.model_json_schema()))
        except Exception:
            pass
    return count_tokens(" ".join(parts))


def _format_tokens(n: int) -> str:
    if n >= 1000:
        return f"{n/1000:.1f}k"
    return str(n)


def build_context_table(
    system_prompt: str,
    tools: list,
    messages: list,
    memory_dir: Path | None = None,
    snapshot_dir: Path | None = None,
    context_limit: int = 128000,
) -> Table:
    """Build a Rich Table showing detailed token breakdown."""

    table = Table(
        title="Context Token Breakdown",
        title_style="bold",
        border_style="dimmed",
        pad_edge=False,
    )
    table.add_column("Category", style="prompt", no_wrap=True)
    table.add_column("Items", style="dimmed", justify="right")
    table.add_column("Tokens", justify="right")
    table.add_column("%", justify="right", style="dimmed")

    # ── System Prompt ──
    sys_tokens = count_tokens(system_prompt)
    pct = f"{sys_tokens / context_limit * 100:.1f}" if context_limit > 0 else "-"
    table.add_row("[bold]System Prompt[/bold]", "", _format_tokens(sys_tokens), pct)

    # ── Tool Definitions ──
    total_tool_tokens = 0
    for tool in tools:
        tt = _estimate_tool_schema_tokens(tool)
        total_tool_tokens += tt
    pct = f"{total_tool_tokens / context_limit * 100:.1f}" if context_limit > 0 else "-"
    table.add_row(
        "[bold]Tool Definitions[/bold]",
        str(len(tools)),
        _format_tokens(total_tool_tokens),
        pct,
    )

    # ── Messages ──
    from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

    human_count = 0
    human_tokens = 0
    ai_count = 0
    ai_tokens = 0
    tool_count = 0
    tool_tokens = 0

    for msg in messages:
        content = msg.content or ""
        t = count_tokens(content)
        if isinstance(msg, HumanMessage):
            human_count += 1
            human_tokens += t
        elif isinstance(msg, AIMessage):
            ai_count += 1
            ai_tokens += t
        elif isinstance(msg, ToolMessage):
            tool_count += 1
            tool_tokens += t

    msg_total = human_tokens + ai_tokens + tool_tokens
    msg_pct = f"{msg_total / context_limit * 100:.1f}" if context_limit > 0 else "-"

    table.add_row("[bold]Messages[/bold]", "", "", "")
    table.add_row("  HumanMessage", str(human_count), _format_tokens(human_tokens), "")
    table.add_row("  AIMessage", str(ai_count), _format_tokens(ai_tokens), "")
    table.add_row("  ToolMessage", str(tool_count), _format_tokens(tool_tokens), "")
    table.add_row("  [bold]Messages subtotal[/bold]", str(len(messages)), _format_tokens(msg_total), msg_pct)

    # ── Memory Files ──
    memory_total = 0
    memory_count = 0
    if memory_dir and memory_dir.exists():
        for f in sorted(memory_dir.iterdir()):
            if f.suffix != ".md":
                continue
            content = f.read_text(encoding="utf-8", errors="replace")
            mt = count_tokens(content)
            memory_total += mt
            memory_count += 1

    if memory_count > 0:
        mpct = f"{memory_total / context_limit * 100:.1f}" if context_limit > 0 else "-"
        table.add_row(
            "[bold]Memory Files[/bold]",
            str(memory_count),
            _format_tokens(memory_total),
            mpct,
        )
    else:
        table.add_row("[bold]Memory Files[/bold]", "0", "0", "0.0")

    # ── Compression Snapshots ──
    snapshot_total = 0
    snapshot_count = 0
    if snapshot_dir and snapshot_dir.exists():
        for f in snapshot_dir.iterdir():
            content = f.read_text(encoding="utf-8", errors="replace")
            snapshot_total += count_tokens(content)
            snapshot_count += 1

    if snapshot_count > 0:
        spct = f"{snapshot_total / context_limit * 100:.1f}" if context_limit > 0 else "-"
        table.add_row(
            "[bold]Compression Snapshots[/bold]",
            str(snapshot_count),
            _format_tokens(snapshot_total),
            spct,
        )

    # ── Total ──
    grand_total = (
        sys_tokens
        + total_tool_tokens
        + msg_total
        + memory_total
        + snapshot_total
    )
    grand_pct = grand_total / context_limit * 100 if context_limit > 0 else 0

    if grand_pct < 60:
        bar_color = "green"
    elif grand_pct < 80:
        bar_color = "yellow"
    else:
        bar_color = "red"

    bar_width = 30
    filled = int(bar_width * min(grand_pct / 100, 1.0))
    bar = "█" * filled + "░" * (bar_width - filled)

    table.add_section()
    table.add_row(
        f"[bold {bar_color}]Total[/bold {bar_color}]",
        "",
        f"[bold {bar_color}]{_format_tokens(grand_total)}[/bold {bar_color}]",
        f"[bold {bar_color}]{grand_pct:.1f}%[/bold {bar_color}]",
    )
    bar_text = Text()
    bar_text.append(f"  [{bar_color}]{bar}[/{bar_color}]")
    bar_text.append(f"  {grand_total}/{context_limit} tokens", style="dimmed")

    table.caption = bar_text

    return table
