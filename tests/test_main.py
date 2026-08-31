import pytest

from pip_code.config.model import PipConfig
from pip_code.main import _apply_env_provider_fallback


PROVIDER_KEYS = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY")


@pytest.fixture(autouse=True)
def _clean_provider_env(monkeypatch):
    for key in PROVIDER_KEYS:
        monkeypatch.delenv(key, raising=False)


def test_falls_back_to_the_only_provider_with_a_key(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-x")
    config = PipConfig()
    _apply_env_provider_fallback(config)
    assert config.model.provider == "deepseek"
    assert config.model.model == "deepseek-v4-flash"


def test_no_fallback_when_provider_explicitly_configured(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-x")
    config = PipConfig(**{"model": {"provider": "anthropic"}})
    _apply_env_provider_fallback(config)
    assert config.model.provider == "anthropic"


def test_no_fallback_when_configured_provider_key_exists(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-x")
    config = PipConfig()
    config.model.api_key = "sk-kept"
    _apply_env_provider_fallback(config)
    assert config.model.provider == "anthropic"
    assert config.model.api_key == "sk-kept"


def test_no_fallback_when_multiple_keys_present(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-x")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-y")
    config = PipConfig()
    _apply_env_provider_fallback(config)
    assert config.model.provider == "anthropic"  # unchanged, error stays explicit


def test_no_fallback_when_no_keys_at_all():
    config = PipConfig()
    _apply_env_provider_fallback(config)
    assert config.model.provider == "anthropic"
