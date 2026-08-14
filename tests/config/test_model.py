import pytest
from pip_code.config.model import (
    AgentConfig,
    ModelConfig,
    PipConfig,
    SandboxConfig,
    ToolsConfig,
)


class TestModelConfig:
    def test_defaults(self):
        cfg = ModelConfig()
        assert cfg.provider == "anthropic"
        assert cfg.model == "claude-sonnet-4-6"
        assert cfg.temperature == 0.0
        assert cfg.api_key is None

    def test_custom_values(self):
        cfg = ModelConfig(provider="openai", model="gpt-5", temperature=0.5)
        assert cfg.provider == "openai"
        assert cfg.temperature == 0.5


class TestToolsConfig:
    def test_defaults(self):
        cfg = ToolsConfig()
        assert cfg.shell_timeout == 120
        assert cfg.allowed_commands == ["*"]


class TestSandboxConfig:
    def test_secure_defaults(self):
        cfg = SandboxConfig()
        assert cfg.enabled
        assert cfg.backend == "auto"
        assert cfg.required
        assert cfg.mode == "workspace-write"
        assert not cfg.network_access


class TestAgentConfig:
    def test_defaults(self):
        cfg = AgentConfig()
        assert cfg.max_iterations == 50
        assert cfg.context_compress_threshold == 80000


class TestPipConfig:
    def test_nested_defaults(self):
        cfg = PipConfig()
        assert cfg.model.provider == "anthropic"
        assert cfg.tools.shell_timeout == 120
        assert cfg.sandbox.required
        assert cfg.agent.max_iterations == 50
