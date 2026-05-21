import os
import sys
import argparse
from pathlib import Path
from pip_code.config.loader import load_config
from pip_code.tools.registry import ToolRegistry
from pip_code.tools.file import read_file_tool, write_file_tool, edit_file_tool
from pip_code.tools.shell import shell_tool
from pip_code.tools.search import grep_tool, glob_tool
from pip_code.tools.task import TaskManager, set_task_manager, task_create_tool, task_update_tool, task_list_tool
from pip_code.context.memory import MemoryManager
from pip_code.tools.memory import (
    set_memory_manager,
    memory_save_tool, memory_update_tool,
    memory_search_tool, memory_delete_tool,
)
from pip_code.tools.spawn import set_spawn_context, spawn_agent_tool
from pip_code.tools.context_status import context_status_tool
from pip_code.context.hook import HookManager
from pip_code.context.permissions import PermissionManager
from pip_code.context.skills import SkillManager
from pip_code.tools.skills import set_skill_manager, skill_load_tool, skill_list_tool
from pip_code.context.mcp import MCPManager
from pip_code.context.loader import load_pip_md, generate_directory_tree
from pip_code.agent.state import AgentState
from pip_code.agent.prompt import build_system_prompt
from pip_code.agent.graph import create_agent_graph
from pip_code.session.checkpoint import create_checkpointer
from pip_code.session.manager import SessionManager
from pip_code.cli.output import Console
from pip_code.cli.repl import run_repl, run_single_shot

import langchain_anthropic
import langchain_openai
import langchain_deepseek

# Monkey-patch: fix reasoning_content round-trip for DeepSeek.
# ChatOpenAI._convert_message_to_dict drops reasoning_content from additional_kwargs,
# but DeepSeek's thinking mode requires it to be passed back verbatim.
# This patch adds reasoning_content to the serialized message dict.
from langchain_openai.chat_models.base import _convert_message_to_dict as _original_convert
from langchain_core.messages import AIMessage


def _patched_convert_message_to_dict(message, api="chat/completions"):
    result = _original_convert(message, api=api)
    if isinstance(message, AIMessage) and "reasoning_content" in message.additional_kwargs:
        rc = message.additional_kwargs["reasoning_content"]
        if rc:
            result["reasoning_content"] = rc
    return result


import langchain_openai.chat_models.base as _openai_base
_openai_base._convert_message_to_dict = _patched_convert_message_to_dict

PROVIDER_MAP = {
    "anthropic": langchain_anthropic.ChatAnthropic,
    "openai": langchain_openai.ChatOpenAI,
    "deepseek": langchain_deepseek.ChatDeepSeek,
}

PROVIDER_ENV_KEY = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
}


def _get_llm(config):
    provider = config.model.provider
    provider_cls = PROVIDER_MAP.get(provider)
    if provider_cls is None:
        raise ValueError(f"Unknown provider: {provider}")

    kwargs = {"model": config.model.model, "temperature": config.model.temperature}

    api_key = config.model.api_key or os.environ.get(PROVIDER_ENV_KEY.get(provider, ""))
    if api_key:
        kwargs["api_key"] = api_key
    else:
        env_var = PROVIDER_ENV_KEY.get(provider, "API_KEY")
        raise ValueError(
            f"No API key found for provider '{provider}'.\n"
            f"Set it via one of:\n"
            f"  1. Environment variable: export {env_var}=your-key\n"
            f"  2. Config file: add 'api_key = \"...\"' to [model] section in ~/.config/pip/pip.toml"
        )

    return provider_cls(**kwargs)


def _resolve_paths():
    user_config_dir = Path.home() / ".config" / "pip"
    user_config_path = user_config_dir / "pip.toml"
    sessions_dir = user_config_dir / "sessions"
    tasks_db = user_config_dir / "tasks.db"
    memory_dir = user_config_dir / "memory"
    return user_config_dir, user_config_path, sessions_dir, tasks_db, memory_dir


def main():
    parser = argparse.ArgumentParser(description="Pip Code -- CLI coding agent")
    parser.add_argument("prompt", nargs="?", default=None, help="Single-shot prompt")
    parser.add_argument("--file", "-f", type=str, default=None, help="Read prompt from file")
    parser.add_argument("--project", "-p", type=str, default=".", help="Project root directory")
    parser.add_argument("--config", "-c", type=str, default=None, help="Path to config file")
    args = parser.parse_args()

    project_root = Path(args.project).resolve()
    _user_config_dir, user_config_path, sessions_dir, tasks_db, memory_dir = _resolve_paths()

    # Config
    user_config = Path(args.config) if args.config else user_config_path
    config = load_config(project_root, user_config_path=user_config)

    # Hook manager
    hook_mgr = HookManager(
        config.hooks,
        project_root=str(project_root),
        thread_id="",
    )

    # Context
    pip_md = load_pip_md(project_root)
    dir_tree = generate_directory_tree(project_root)

    # Tools
    registry = ToolRegistry()
    registry.register(read_file_tool, ["file"])
    registry.register(write_file_tool, ["file"])
    registry.register(edit_file_tool, ["file"])
    registry.register(shell_tool, ["shell"])
    registry.register(grep_tool, ["search"])
    registry.register(glob_tool, ["search"])
    registry.register(task_create_tool, ["task"])
    registry.register(task_update_tool, ["task"])
    registry.register(task_list_tool, ["task"])
    registry.register(memory_save_tool, ["memory"])
    registry.register(memory_update_tool, ["memory"])
    registry.register(memory_search_tool, ["memory"])
    registry.register(memory_delete_tool, ["memory"])
    registry.register(spawn_agent_tool, ["agent"])
    registry.register(context_status_tool, ["agent"])
    registry.register(skill_load_tool, ["skill"])
    registry.register(skill_list_tool, ["skill"])

    # Task manager
    task_manager = TaskManager(tasks_db)
    set_task_manager(task_manager)

    # Memory manager
    memory_manager = MemoryManager(memory_dir)
    set_memory_manager(memory_manager)

    # Skills
    skills_dir = project_root / "SKILLS"
    skill_manager = SkillManager(skills_dir)
    set_skill_manager(skill_manager)

    # MCP servers
    mcp_manager = MCPManager(config.mcp_servers)
    mcp_tools = mcp_manager.load_tools()
    for tool in mcp_tools:
        registry.register(tool, ["mcp"])

    # Build system prompt (after managers are initialized)
    system_prompt = build_system_prompt(
        pip_md_content=pip_md, directory_tree=dir_tree,
        memory_index=memory_manager.get_index(),
        skills_index=skill_manager.get_index(),
    )

    # LLM
    llm = _get_llm(config)

    # Spawn context (provides LLM + tool resolver to spawn_agent)
    def _resolve_tools(names: list[str]) -> list:
        return [t for t in registry.get_all() if t.name in names]

    set_spawn_context(llm=llm, tool_registry=_resolve_tools)

    # Session
    session_manager = SessionManager(sessions_dir)
    checkpointer = create_checkpointer(sessions_dir / "checkpoints.db")

    # Permissions
    perm_mgr = PermissionManager(
        project_root=project_root,
        user_config_dir=Path(Path.home(), ".config", "pip"),
    )
    perm_mgr.set_mode(config.agent.permissions_mode)

    # Graph
    tools = registry.get_all()
    graph = create_agent_graph(
        llm=llm,
        system_prompt=system_prompt,
        tools=tools,
        checkpointer=checkpointer,
        max_iterations=config.agent.max_iterations,
        hook_mgr=hook_mgr,
        agent_config=config.agent,
        perm_mgr=perm_mgr,
    )

    # State
    initial_state = AgentState(
        messages=[],
        project_context=str(project_root),
        iteration_count=0,
    )

    # Console
    console = Console()

    # Run
    single_shot_prompt = None
    if args.file:
        single_shot_prompt = Path(args.file).read_text()
    elif args.prompt:
        single_shot_prompt = args.prompt

    # SessionStart hook
    result = hook_mgr.run("SessionStart", {})
    if not result.continue_:
        console.print_error(f"SessionStart hook blocked: {result.reason}")
        sys.exit(1)

    if single_shot_prompt:
        exit_code = run_single_shot(
            graph, checkpointer, session_manager, task_manager, hook_mgr,
            single_shot_prompt, project_root, initial_state, console,
            perm_mgr=perm_mgr,
        )
        hook_mgr.run("SessionStop", {})
        sys.exit(exit_code)
    else:
        exit_code = run_repl(
            graph, checkpointer, session_manager, task_manager, hook_mgr,
            project_root, initial_state, console,
            llm=llm, agent_config=config.agent,
            perm_mgr=perm_mgr,
            system_prompt=system_prompt,
            tools=tools,
        )
        hook_mgr.run("SessionStop", {})
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
