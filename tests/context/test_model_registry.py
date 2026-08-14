from pip_code.context.model_registry import ModelProfile, ModelRegistry, parse_model_reference


def test_resolves_most_specific_profile():
    registry = ModelRegistry()
    profile = registry.resolve("openai", "gpt-5-mini-2025-08-07")
    assert profile.pattern == "gpt-5-mini"
    assert profile.context_window == 400000
    assert profile.capability == "economy"


def test_unknown_model_has_safe_unpriced_fallback():
    profile = ModelRegistry().resolve("custom", "new-model")
    assert profile.context_window == 128000
    assert profile.estimate_cost(1000, 1000) is None


def test_cost_estimate_and_reference_parsing():
    profile = ModelProfile("test", "cheap", 1000, 1.0, 2.0)
    assert profile.estimate_cost(1_000_000, 500_000) == 2.0
    assert parse_model_reference("openai:gpt-5-mini", "anthropic") == (
        "openai",
        "gpt-5-mini",
    )
    assert parse_model_reference("claude-haiku", "anthropic") == (
        "anthropic",
        "claude-haiku",
    )
