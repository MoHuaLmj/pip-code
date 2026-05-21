import pytest
from pathlib import Path
from pip_code.config.loader import load_config
from pip_code.config.model import PipConfig


class TestLoadConfig:
    def test_load_defaults_when_no_files(self, project_root):
        cfg = load_config(project_root)
        assert isinstance(cfg, PipConfig)
        assert cfg.model.provider == "anthropic"

    def test_load_project_config(self, project_root):
        (project_root / "pip.toml").write_text("""
[model]
provider = "openai"
model = "gpt-5"
""")
        cfg = load_config(project_root)
        assert cfg.model.provider == "openai"
        assert cfg.model.temperature == 0.0  # default preserved

    def test_project_overrides_user(self, project_root, tmp_path):
        user_dir = tmp_path / "config"
        user_dir.mkdir(parents=True)
        user_config = user_dir / "pip.toml"
        user_config.write_text("[agent]\nmax_iterations = 100\n")
        (project_root / "pip.toml").write_text("[agent]\nmax_iterations = 30\n")
        cfg = load_config(project_root, user_config_path=user_config)
        assert cfg.agent.max_iterations == 30

    def test_user_config_only(self, project_root, tmp_path):
        user_dir = tmp_path / "config"
        user_dir.mkdir(parents=True)
        user_config = user_dir / "pip.toml"
        user_config.write_text("[tools]\nshell_timeout = 300\n")
        cfg = load_config(project_root, user_config_path=user_config)
        assert cfg.tools.shell_timeout == 300
