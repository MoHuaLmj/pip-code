import os
import sys
import argparse
from pathlib import Path
from pip_code.config.loader import load_config
from pip_code.tools.registry import ToolRegistry
from pip_code.tools.file import read_file_tool, write_file_tool, edit_file_tool
from pip_code.tools.shell import set_sandbox_runner, shell_tool
from pip_code.tools.search import grep_tool, glob_tool
from pip_code.tools.path_guard import configure_path_guard
from pip_code.tools.task import TaskManager, set_task_manager, task_create_tool, task_update_tool, task_list_tool
from pip_code.context.memory import MemoryManager
from pip_code.tools.memory import (
    set_memory_manager,
    memory_save_tool, memory_update_tool,
    memory_search_tool, memory_delete_tool,
)
from pip_code.tools.spawn import set_spawn_context, spawn_agent_tool
from pip_code.tools.context_status import make_context_status_tool
from pip_code.context.hook import HookManager
from pip_code.context.permissions import PermissionManager
from pip_code.context.skills import SkillManager
from pip_code.tools.skills import set_skill_manager, skill_load_tool, skill_list_tool
from pip_code.context.mcp import MCPManager
from pip_code.context.loader import load_pip_md, generate_directory_tree
from pip_code.agent.state import AgentState
from pip_code.agent.prompt import build_system_prompt
from pip_code.agent.graph import create_agent_graph
from pip_code.agent.delegation import DelegationPolicy
from pip_code.context.model_registry import ModelRegistry, parse_model_reference
from pip_code.context.token_count import count_tokens, estimate_tool_schema_tokens
from pip_code.session.checkpoint import create_checkpointer
from pip_code.session.manager import SessionManager
from pip_code.sandbox.runner import SandboxError, SandboxRunner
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

_FALLBACK_MODELS = {
    "deepseek": "deepseek-v4-flash",
    "openai": "gpt-5.6-terra",
    "anthropic": "claude-sonnet-4-6",
}


def _apply_env_provider_fallback(config):
    """Zero-config startup: when the provider was never explicitly configured
    and its API key is missing, switch to the single provider that has a key
    in the environment (plus that provider's default model)."""
    model = config.model
    if model.api_key or os.environ.get(PROVIDER_ENV_KEY.get(model.provider, "")):
        return
    if "provider" in model.model_fields_set:
        return
    available = [p for p, env in PROVIDER_ENV_KEY.items() if os.environ.get(env)]
    if len(available) == 1:
        provider = available[0]
        model.provider = provider
        if "model" not in model.model_fields_set:
            model.model = _FALLBACK_MODELS[provider]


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
            f"  2. Config file: add 'api_key = \"...\"' to [model] section in ~/.config/pip-code/pip.toml"
        )

    return provider_cls(**kwargs)


def _resolve_paths():
    user_config_dir = Path.home() / ".config" / "pip-code"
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
    parser.add_argument(
        "--sandbox-doctor",
        action="store_true",
        help="Probe Bubblewrap/Landlock support and exit",
    )
    args = parser.parse_args()

    project_root = Path(args.project).resolve()
    _user_config_dir, user_config_path, sessions_dir, tasks_db, memory_dir = _resolve_paths()

    # Config
    user_config = Path(args.config) if args.config else user_config_path
    config = load_config(project_root, user_config_path=user_config)
    _apply_env_provider_fallback(config)

    sandbox_config = config.sandbox
    if args.sandbox_doctor:
        sandbox_config = sandbox_config.model_copy(update={"required": False})
    try:
        sandbox_runner = SandboxRunner.create(project_root, sandbox_config)
    except SandboxError as exc:
        parser.error(
            f"sandbox setup failed: {exc}. Run --sandbox-doctor for details or "
            "set [sandbox] enabled = false to opt out explicitly."
        )
    if args.sandbox_doctor:
        print(sandbox_runner.doctor_report())
        return

    active_sandbox = sandbox_runner if config.sandbox.enabled else None
    set_sandbox_runner(active_sandbox)
    configure_path_guard(sandbox_runner.policy if config.sandbox.enabled else None)

    model_registry = ModelRegistry()
    main_profile = model_registry.resolve(config.model.provider, config.model.model)
    if "context_limit" not in config.agent.model_fields_set:
        config.agent.context_limit = main_profile.context_window

    # Hook manager
    hook_mgr = HookManager(
        config.hooks,
        project_root=str(project_root),
        thread_id="",
        sandbox_runner=active_sandbox,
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
    mcp_manager = MCPManager(
        config.mcp_servers,
        sandbox_runner=active_sandbox,
        project_root=project_root,
    )
    mcp_tools = mcp_manager.load_tools()
    for tool in mcp_tools:
        registry.register(tool, ["mcp"])

    # Build system prompt (after managers are initialized)
    system_prompt = build_system_prompt(
        pip_md_content=pip_md, directory_tree=dir_tree,
        memory_index=memory_manager.get_index(),
        skills_index=skill_manager.get_index(),
    )

    def _fixed_context_tokens() -> int:
        return count_tokens(system_prompt) + sum(
            estimate_tool_schema_tokens(tool) for tool in registry.get_all()
        )

    context_status_tool = make_context_status_tool(
        context_limit=config.agent.context_limit,
        base_tokens=_fixed_context_tokens,
    )
    registry.register(context_status_tool, ["agent"])

    # LLM
    llm = _get_llm(config)

    # Tool resolver and lazy sub-model factory used by spawn_agent.
    def _resolve_tools(names: list[str]) -> list:
        return [t for t in registry.get_all() if t.name in names]

    submodel_cache = {}

    def _spawn_model_factory(reference: str):
        provider, model_name = parse_model_reference(reference, config.model.provider)
        cache_key = (provider, model_name)
        if cache_key not in submodel_cache:
            child_model = config.model.model_copy(
                update={
                    "provider": provider,
                    "model": model_name,
                    "api_key": config.model.api_key if provider == config.model.provider else None,
                }
            )
            child_config = config.model_copy(update={"model": child_model})
            submodel_cache[cache_key] = _get_llm(child_config)
        return submodel_cache[cache_key], model_registry.resolve(provider, model_name)

    # Session
    session_manager = SessionManager(sessions_dir)
    session_manager.cleanup()
    checkpointer = create_checkpointer(sessions_dir / "checkpoints.db")

    # Permissions
    perm_mgr = PermissionManager(
        project_root=project_root,
        user_config_dir=Path(Path.home(), ".config", "pip-code"),
    )
    perm_mgr.set_mode(config.agent.permissions_mode)

    set_spawn_context(
        llm=llm,
        tool_registry=_resolve_tools,
        model_factory=_spawn_model_factory,
        main_provider=config.model.provider,
        main_model=config.model.model,
        agent_config=config.agent,
        hook_mgr=hook_mgr,
        perm_mgr=perm_mgr,
    )

    # Graph
    tools = registry.get_all()
    base_context_tokens = count_tokens(system_prompt) + sum(
        estimate_tool_schema_tokens(tool) for tool in tools
    )
    delegation_policy = DelegationPolicy(
        context_limit=config.agent.context_limit,
        base_tokens=base_context_tokens,
    )
    graph = create_agent_graph(
        llm=llm,
        system_prompt=system_prompt,
        tools=tools,
        checkpointer=checkpointer,
        max_iterations=config.agent.max_iterations,
        hook_mgr=hook_mgr,
        agent_config=config.agent,
        perm_mgr=perm_mgr,
        delegation_policy=delegation_policy,
        base_context_tokens=base_context_tokens,
    )

    # State
    initial_state = AgentState(
        messages=[],
        project_context=str(project_root),
        iteration_count=0,
        sub_agent_results={},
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
        mcp_manager.close()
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
        mcp_manager.close()
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
