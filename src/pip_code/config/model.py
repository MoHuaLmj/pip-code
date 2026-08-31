from pydantic import BaseModel, Field


class ModelConfig(BaseModel):
    provider: str = "anthropic"
    model: str = "claude-sonnet-4-6"
    temperature: float = 0.0
    api_key: str | None = None


class ToolsConfig(BaseModel):
    shell_timeout: int = 120
    allowed_commands: list[str] = ["*"]


class SandboxConfig(BaseModel):
    enabled: bool = True
    backend: str = "auto"  # auto | bubblewrap | landlock
    required: bool = True
    mode: str = "workspace-write"  # read-only | workspace-write
    network_access: bool = False
    protect_git: bool = True
    protect_pip_config: bool = True
    denied_read_patterns: list[str] = Field(
        default_factory=lambda: [".env", ".env.*"]
    )
    extra_read_paths: list[str] = Field(default_factory=list)
    extra_write_paths: list[str] = Field(default_factory=list)
    pass_env: list[str] = Field(
        default_factory=lambda: ["PATH", "LANG", "LC_ALL", "LC_CTYPE", "TERM", "TZ"]
    )
    cpu_seconds: int = Field(default=120, ge=1, le=86400)
    memory_mb: int = Field(default=2048, ge=64, le=1048576)
    max_processes: int = Field(default=128, ge=1, le=65536)
    max_open_files: int = Field(default=1024, ge=32, le=1048576)
    max_file_size_mb: int = Field(default=1024, ge=1, le=1048576)
    max_output_bytes: int = Field(default=10_000_000, ge=1024, le=1_000_000_000)


class AgentConfig(BaseModel):
    max_iterations: int = 50
    context_compress_threshold: int = 80000  # deprecated, kept for backward compat
    context_limit: int = 128000
    compress_conservative_threshold: float = Field(default=0.70, ge=0.1, le=1.0)
    compress_aggressive_threshold: float = Field(default=0.85, ge=0.1, le=1.0)
    l0_trim_threshold: int = 500
    compress_snapshot_enabled: bool = True
    permissions_mode: str = "ask"   # ask | auto | plan
    sub_agent_model: str | None = None  # provider:model or bare model name
    sub_agent_max_iterations: int = Field(default=15, ge=1, le=100)
    sub_agent_max_concurrency: int = Field(default=3, ge=1, le=16)
    sub_agent_max_depth: int = Field(default=1, ge=1, le=4)
    sub_agent_result_max_chars: int = Field(default=12000, ge=1000, le=100000)
    sub_agent_allowed_tools: list[str] = Field(
        default_factory=lambda: ["read_file", "grep", "glob"]
    )


class PermissionRule(BaseModel):
    tool: str = "*"        # tool name, supports * wildcard
    pattern: str = "*"     # arg pattern, supports * wildcard
    action: str = "ask"    # allow | ask | deny


class PermissionsConfig(BaseModel):
    default_mode: str = "ask"   # ask | auto | plan
    rules: list[PermissionRule] = []


class HookConfig(BaseModel):
    command: str = ""
    on_error: str = "warn"    # warn | block
    timeout: int = 10          # seconds


class HooksConfig(BaseModel):
    SessionStart: HookConfig | None = None
    SessionStop: HookConfig | None = None
    PreToolUse: HookConfig | None = None
    PostToolUse: HookConfig | None = None
    UserPromptSubmit: HookConfig | None = None


class MCPServerConfig(BaseModel):
    name: str
    command: str
    args: list[str] = []
    env: dict[str, str] = {}
    timeout: int = Field(default=30, ge=1, le=300, description="Tool loading timeout in seconds")


class PipConfig(BaseModel):
    model: ModelConfig = ModelConfig()
    tools: ToolsConfig = ToolsConfig()
    sandbox: SandboxConfig = SandboxConfig()
    agent: AgentConfig = AgentConfig()
    hooks: HooksConfig = HooksConfig()
    mcp_servers: list[MCPServerConfig] = []
