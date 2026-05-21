from pydantic import BaseModel, Field


class ModelConfig(BaseModel):
    provider: str = "anthropic"
    model: str = "claude-sonnet-4-6"
    temperature: float = 0.0
    api_key: str | None = None


class ToolsConfig(BaseModel):
    shell_timeout: int = 120
    allowed_commands: list[str] = ["*"]


class AgentConfig(BaseModel):
    max_iterations: int = 50
    context_compress_threshold: int = 80000  # deprecated, kept for backward compat
    context_limit: int = 128000
    compress_conservative_threshold: float = Field(default=0.70, ge=0.1, le=1.0)
    compress_aggressive_threshold: float = Field(default=0.85, ge=0.1, le=1.0)
    l0_trim_threshold: int = 500
    compress_snapshot_enabled: bool = True
    permissions_mode: str = "ask"   # ask | auto | plan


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


class PipConfig(BaseModel):
    model: ModelConfig = ModelConfig()
    tools: ToolsConfig = ToolsConfig()
    agent: AgentConfig = AgentConfig()
    hooks: HooksConfig = HooksConfig()
    mcp_servers: list[MCPServerConfig] = []
