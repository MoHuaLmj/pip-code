# Pip Code

An open-source Claude Code alternative — an interactive CLI coding agent built with LangChain and LangGraph.

```bash
pip-code "Refactor the auth module to use JWT"
```

---

## Features

- **Think → Route → Tools Agent loop** powered by LangGraph StateGraph with automatic checkpointing
- **16+ built-in tools**: file read/write/edit (exact string replacement), shell execution with dangerous command detection (9 patterns), literal grep and glob search, task tracking (SQLite), persistent memory (Markdown + YAML frontmatter), sub-agent spawning, context monitoring, and skill loading
- **Multi-provider LLM support**: Anthropic, OpenAI, DeepSeek — switch via a single config line
- **Protocol-safe layered context compression**: L0/L1/L2 classification over complete tool-call blocks, persistent checkpoint replacement, L1 summarization, fallback, and snapshots
- **Cost-aware sub-agent delegation**: deterministic DIRECT/PREFER/REQUIRE policy, live graph-state context metrics, selectable child models, price estimates, and bounded isolated execution
- **Security & permissions**: built-in dangerous command deny (9 patterns), sensitive file protection, three danger levels (dangerous/sensitive/safe), three modes (ask/auto/plan), interactive arrow-key confirmation dialog, persistent user rules
- **OS-enforced sandbox**: Bubblewrap mount/PID/user/IPC/network namespaces on Linux/WSL2, automatic Landlock + seccomp fallback, workspace-only writes, secret masking, resource/output limits, and fail-closed startup
- **MCP integration**: connect external tools via Model Context Protocol (stdio), with async-to-sync wrapping and error augmentation
- **Hook system**: 5 lifecycle events (SessionStart/Stop, Pre/PostToolUse, UserPromptSubmit) with shell commands and JSON flow control
- **Skills system**: pluggable skill directories with YAML frontmatter — load at runtime to override agent behavior
- **Session management**: SQLite-backed sessions with resume, fork, and 30-day auto-cleanup
- **`/context` command**: detailed token breakdown by category (System, Tools, Messages, Memory, Snapshots) with Rich tables and colored progress bars
- **Per-turn status line**: context usage percentage + token count + message count, color-coded
- **Rich terminal UI**: custom theme, Markdown rendering, emoji tool icons, prompt_toolkit input with history
- **Slash command suggestions**: type `/` to open a command menu with descriptions, prefix filtering, and Tab/arrow-key selection

---

## Installation

**Requirements**: Python 3.11+, [uv](https://docs.astral.sh/uv/), Linux or WSL2. Bubblewrap is recommended; Linux 5.13+ Landlock is used as the automatic fallback.

```bash
git clone https://github.com/your-org/pip-code.git
cd pip-code
sudo apt-get install bubblewrap  # Ubuntu / Debian / WSL2
uv tool install --editable .

# Optional: create the project environment with development dependencies
uv sync --extra dev
```

Set your API key:

```bash
# Anthropic
export ANTHROPIC_API_KEY=sk-ant-...

# OpenAI
export OPENAI_API_KEY=sk-...

# DeepSeek
export DEEPSEEK_API_KEY=sk-...
```

---

## Quick Start

```bash
# Interactive REPL mode
pip-code

# Single-shot mode
pip-code "What does this project do?"

# Read prompt from file
pip-code --file instructions.txt

# Specify a different project directory
pip-code --project /path/to/another/project

# Check the active sandbox backend and host capabilities
pip-code --sandbox-doctor
```

### REPL Commands

Type `/` to show available commands. Continue typing to filter, then use Tab or the arrow keys to select a suggestion.

| Command | Description |
|---------|-------------|
| `/help` | Show help |
| `/quit` | Exit |
| `/clear` | Start a new session |
| `/compress` | Manually compress context |
| `/context` | Detailed token breakdown |
| `/sessions` | Browse past sessions |
| `/resume <n>` | Resume a past session |
| `/fork <n>` | Fork a past session |
| `/permissions` | Show permission mode and recent intercepts |
| `/mode ask` | Confirm dangerous operations (default) |
| `/mode auto` | Deny rules only, rest auto-allowed |
| `/mode plan` | Read-only — writes and executes blocked |

---

## Configuration

Two-layer config, project-level overrides user-level:

| Level | Path | Priority |
|-------|------|----------|
| User | `~/.config/pip-code/pip.toml` | Base |
| Project | `<project_root>/pip.toml` | Override |

```toml
[model]
provider = "deepseek"
model = "deepseek-v4-flash"
temperature = 0.0

[tools]
shell_timeout = 120

[sandbox]
enabled = true
backend = "auto"             # auto | bubblewrap | landlock
required = true               # fail closed when no backend is usable
mode = "workspace-write"     # read-only | workspace-write
network_access = false
protect_git = true
protect_pip_config = true
cpu_seconds = 120
memory_mb = 2048
max_output_bytes = 10000000

[agent]
max_iterations = 50
context_limit = 128000          # omit to infer from the model registry
permissions_mode = "ask"    # ask | auto | plan
sub_agent_model = "openai:gpt-5-mini"  # optional cheaper child model
sub_agent_max_concurrency = 3
sub_agent_max_depth = 1
sub_agent_allowed_tools = ["read_file", "grep", "glob"]

# MCP servers
[[mcp_servers]]
name = "web"
command = "npx"
args = ["-y", "open-websearch@latest"]
env = { NODE_ENV = "production", MODE = "stdio" }
```

Add a `PIP.md` file to your project root for project-specific instructions (similar to `CLAUDE.md`).

---

## Architecture

```
User Input → REPL → Hook (UserPromptSubmit)
                 → Agent Graph (Think → Route → Tools)
                    ├── Think: LLM + system prompt + context compression
                    ├── Route: tool_calls? → Tools : → End
                    └── Tools: Hook (PreToolUse) → Permission Check → Execute → Hook (PostToolUse)
                 → Checkpoint (SqliteSaver) → Response Output
```

See [docs/PIP_CODE_FEATURES.md](docs/PIP_CODE_FEATURES.md) for a detailed breakdown of all features.

---

## Running Tests

```bash
python -m pytest tests/ -v
```

230 tests across config, tools, agent, context, session, CLI, integration, and real Bubblewrap/Landlock isolation.

---

## Project Structure

```
src/pip_code/
├── main.py              # Entry point, assembly, DeepSeek patch
├── config/              # Pydantic models + TOML loader
├── agent/               # StateGraph, nodes, prompts, sub-agent
├── tools/               # 16+ tools (file, shell, search, task, memory, spawn, skills, context)
├── context/             # Compression, memory, skills, MCP, hooks, permissions, token count
├── sandbox/             # Policy, Bubblewrap runner, Landlock/seccomp helper
├── session/             # SQLite checkpoint + session manager
└── cli/                 # Rich console, REPL, context command, permissions UI
```

---

## License

MIT
