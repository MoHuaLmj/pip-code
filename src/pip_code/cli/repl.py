import sys
import logging
import time
from pathlib import Path
from langchain_core.messages import HumanMessage
from pip_code.agent.state import AgentState
from pip_code.cli.output import Console
from pip_code.config.model import AgentConfig
from pip_code.session.manager import _sanitize
from pip_code.cli.context_command import build_context_table, get_context_stats, ContextStats

logger = logging.getLogger(__name__)


def _handle_user_input(
    user_input, session_manager, task_manager, hook_mgr,
    thread_id, config, initial_state, console, graph,
):
    """Process a single user input through the agent graph."""
    session_manager.touch_thread(thread_id)
    session_manager.increment_message_count(thread_id)

    # UserPromptSubmit hook
    hook_result = hook_mgr.run("UserPromptSubmit", {"prompt": user_input})
    if not hook_result.continue_:
        console.print_warning(f"Input blocked by hook: {hook_result.reason}")
        return config
    effective_prompt = user_input
    if hook_result.context:
        effective_prompt = f"{user_input}\n\n[Hook context: {hook_result.context}]"

    human_msg = HumanMessage(content=effective_prompt)
    state = dict(initial_state)
    state["messages"] = [human_msg]

    try:
        streamed = False
        batch_start: list[float | None] = [None]
        for mode, payload in graph.stream(
            state, config, stream_mode=["updates", "messages"]
        ):
            if mode == "messages":
                chunk, metadata = payload
                # Only streamed LLM response tokens carry the tag; tool results
                # and internal calls (compression) are left to the updates path
                if "pip-response" not in (metadata.get("tags") or []):
                    continue
                text = chunk.content if isinstance(chunk.content, str) else ""
                if text:
                    console.stream_token(text)
                    streamed = True
                continue

            # updates mode
            console.end_stream()  # close any live segment before tool lines
            for node_name, node_output in payload.items():
                if node_name == "tools":
                    started = batch_start[0]
                    elapsed = time.time() - started if started else 0.0
                    for msg in node_output.get("messages", []):
                        console.print_tool_result(
                            msg.name if hasattr(msg, 'name') else "tool",
                            str(msg.content)[:200],
                            elapsed,
                        )
                    batch_start[0] = None
                elif node_name == "think":
                    msgs = node_output.get("messages", [])
                    for msg in msgs:
                        if hasattr(msg, "tool_calls") and msg.tool_calls:
                            for tc in msg.tool_calls:
                                console.print_tool_call(tc["name"], tc["args"])
                    if not streamed and msgs and hasattr(msgs[-1], "content") and msgs[-1].content:
                        console.print_response(msgs[-1].content)
                    if msgs and getattr(msgs[-1], "tool_calls", None):
                        batch_start[0] = time.time()
    except Exception as e:
        console.print_error(str(e))

    return config


def _start_new_session(session_manager, task_manager, hook_mgr, first_prompt=""):
    """Create a new session thread."""
    thread_id = session_manager.create_thread(first_prompt=first_prompt)
    config = {"configurable": {"thread_id": thread_id}}
    task_manager.set_thread_id(thread_id)
    hook_mgr.thread_id = thread_id
    return thread_id, config


def _fork_session(graph, session_manager, task_manager, hook_mgr, idx, console):
    """Copy a past session's messages into a freshly created thread."""
    old_tid = session_manager.get_thread_id_by_index(idx)
    if old_tid is None:
        console.print_error(f"Session #{idx} not found.")
        return None, None
    try:
        old_state = graph.get_state({"configurable": {"thread_id": old_tid}})
    except Exception:
        old_state = None

    thread_id, config = _start_new_session(
        session_manager, task_manager, hook_mgr,
        first_prompt="(forked)",
    )
    if old_state and old_state.values and "messages" in old_state.values:
        old_msgs = old_state.values["messages"]
        if old_msgs:
            graph.update_state(config, {"messages": old_msgs})
            console.print_info(f"Forked session #{idx} — {len(old_msgs)} messages carried over.")
    console.print_info(f"Forked from #{idx} as new session.")
    return thread_id, config


def _compute_repl_stats(graph, config, context_limit: int) -> ContextStats:
    """Compute context stats from current graph state. Returns zero stats on error."""
    try:
        current_state = graph.get_state(config)
        if current_state.values and "messages" in current_state.values:
            return get_context_stats(current_state.values["messages"], context_limit)
    except Exception:
        pass
    return ContextStats(0, context_limit, 0, 0.0)


def run_repl(
    graph,
    checkpointer,
    session_manager,
    task_manager,
    hook_mgr,
    project_root: Path,
    initial_state: AgentState,
    console: Console,
    llm=None,
    agent_config: AgentConfig | None = None,
    perm_mgr=None,
    system_prompt: str = "",
    tools: list | None = None,
):
    thread_id, config = _start_new_session(session_manager, task_manager, hook_mgr)
    console.print_welcome(str(project_root))

    while True:
        try:
            limit = agent_config.context_limit if agent_config else 128000
            stats = _compute_repl_stats(graph, config, limit)
            user_input = console.prompt("▸", stats=stats)
        except (KeyboardInterrupt, EOFError):
            console.print("\nGoodbye!")
            break

        user_input = _sanitize(user_input)
        cmd = user_input.strip()

        if cmd == "/quit":
            break

        if cmd == "/help":
            console.print_help()
            continue

        if cmd == "/permissions":
            mode = perm_mgr.get_mode() if perm_mgr else "unknown"
            console.print(f"[dimmed]Mode:[/dimmed] [prompt]{mode}[/prompt]")
            if perm_mgr:
                records = perm_mgr.get_recent_intercepts(10)
                if records:
                    import datetime
                    for r in records:
                        ts = datetime.datetime.fromtimestamp(r["timestamp"]).strftime("%H:%M:%S")
                        action_style = "success" if r["action"] == "allow" else "error"
                        console.print(
                            f"  [dimmed]{ts}[/dimmed]  [{action_style}]{r['action']:>5}[/{action_style}]  "
                            f"{r['tool_name']}: {r['tool_args'][:80]}  [dimmed]({r['reason'][:60]})[/dimmed]"
                        )
                else:
                    console.print("  [dimmed](no interception records)[/dimmed]")
            continue

        if cmd == "/mode ask":
            if perm_mgr:
                perm_mgr.set_mode("ask")
                console.print_info("Mode: ask (will confirm dangerous operations)")
            continue

        if cmd == "/mode auto":
            if perm_mgr:
                perm_mgr.set_mode("auto")
                console.print_info("Mode: auto (deny rules only, rest auto-allowed)")
            continue

        if cmd == "/mode plan":
            if perm_mgr:
                perm_mgr.set_mode("plan")
                console.print_info("Mode: plan (read-only, writes/executes blocked)")
            continue

        if cmd == "/compress":
            if llm is None or agent_config is None:
                console.print_error("Compression not available (missing LLM or config)")
                continue

            try:
                current_state = graph.get_state(config)
            except Exception as e:
                console.print_error(f"Could not read current state: {e}")
                continue

            if not current_state.values or "messages" not in current_state.values:
                console.print_info("No messages to compress.")
                continue

            messages = list(current_state.values["messages"])
            if not messages:
                console.print_info("No messages to compress.")
                continue

            from pip_code.context.compression import (
                _estimate_tokens,
                compress_messages,
                replacement_messages,
            )

            total_tokens = sum(_estimate_tokens(m.content or "") for m in messages)
            pct = total_tokens / agent_config.context_limit * 100 if agent_config.context_limit else 0

            compressed, log = compress_messages(
                messages,
                threshold_pct=0.0,
                context_limit=agent_config.context_limit,
                llm=llm,
                snapshot_dir=(
                    project_root / ".pip" / "compression_snapshots"
                    if agent_config.compress_snapshot_enabled
                    else None
                ),
                l0_threshold=agent_config.l0_trim_threshold,
            )
            logger.info(log)

            after_tokens = sum(_estimate_tokens(m.content or "") for m in compressed)
            after_pct = after_tokens / agent_config.context_limit * 100 if agent_config.context_limit else 0

            graph.update_state(config, {"messages": replacement_messages(compressed)})
            detail = log.split("\n")[0].split("  |")[0] if log else ""
            console.print_compression(pct, after_pct, detail)
            continue

        if cmd == "/clear":
            thread_id, config = _start_new_session(session_manager, task_manager, hook_mgr)
            console.print_info("Started new session.")
            continue

        if cmd == "/sessions":
            console.print_sessions(session_manager.format_session_list())
            continue

        if cmd.startswith("/resume "):
            try:
                idx = int(cmd.split()[1])
            except (ValueError, IndexError):
                console.print_error("Usage: /resume <session_number>")
                continue
            old_tid = session_manager.get_thread_id_by_index(idx)
            if old_tid is None:
                console.print_error(f"Session #{idx} not found.")
                continue
            thread_id = old_tid
            config = {"configurable": {"thread_id": thread_id}}
            task_manager.set_thread_id(thread_id)
            hook_mgr.thread_id = thread_id
            session_manager.touch_thread(thread_id)
            console.print_info(f"Resumed session #{idx}.")
            continue

        if cmd.startswith("/fork "):
            try:
                idx = int(cmd.split()[1])
            except (ValueError, IndexError):
                console.print_error("Usage: /fork <session_number>")
                continue
            thread_id, config = _fork_session(
                graph, session_manager, task_manager, hook_mgr, idx, console
            )
            continue

        if cmd == "/context":
            try:
                current_state = graph.get_state(config)
                msgs = (
                    list(current_state.values["messages"])
                    if current_state.values and "messages" in current_state.values
                    else []
                )
            except Exception as e:
                console.print_error(f"Could not read state: {e}")
                continue

            memory_dir = Path.home() / ".config" / "pip-code" / "memory"
            snapshot_dir = project_root / ".pip" / "compression_snapshots"

            table = build_context_table(
                system_prompt=system_prompt,
                tools=tools or [],
                messages=msgs,
                memory_dir=memory_dir if memory_dir.exists() else None,
                snapshot_dir=snapshot_dir if snapshot_dir.exists() else None,
                context_limit=agent_config.context_limit if agent_config else 128000,
            )
            console.print(table)
            continue

        if cmd.startswith("/"):
            console.print_warning(
                f"Unknown slash command: {cmd}. Type /help to list available commands."
            )
            continue

        if not cmd:
            continue

        session_manager.set_first_prompt(thread_id, user_input)

        config = _handle_user_input(
            user_input, session_manager, task_manager, hook_mgr,
            thread_id, config, initial_state, console, graph,
        )

    return 0


def run_single_shot(
    graph,
    checkpointer,
    session_manager,
    task_manager,
    hook_mgr,
    prompt: str,
    project_root: Path,
    initial_state: AgentState,
    console: Console,
    perm_mgr=None,
):
    prompt = _sanitize(prompt)

    thread_id = session_manager.create_thread(first_prompt=prompt)
    config = {"configurable": {"thread_id": thread_id}}
    task_manager.set_thread_id(thread_id)
    hook_mgr.thread_id = thread_id

    hook_result = hook_mgr.run("UserPromptSubmit", {"prompt": prompt})
    if not hook_result.continue_:
        console.print_warning(f"Input blocked by hook: {hook_result.reason}")
        return 1
    effective_prompt = prompt
    if hook_result.context:
        effective_prompt = f"{prompt}\n\n[Hook context: {hook_result.context}]"

    human_msg = HumanMessage(content=effective_prompt)
    state = dict(initial_state)
    state["messages"] = [human_msg]
    session_manager.increment_message_count(thread_id)

    try:
        final_state = graph.invoke(state, config)
        last_msg = final_state["messages"][-1]
        if hasattr(last_msg, "content") and last_msg.content:
            console.print_response(last_msg.content)
    except Exception as e:
        console.print_error(str(e))
        return 1

    return 0
