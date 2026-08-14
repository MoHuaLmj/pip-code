"""Model capability and token-price registry used by context and spawn control."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelProfile:
    provider: str
    pattern: str
    context_window: int
    input_usd_per_million: float | None
    output_usd_per_million: float | None
    capability: str = "balanced"

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float | None:
        if self.input_usd_per_million is None or self.output_usd_per_million is None:
            return None
        return (
            input_tokens * self.input_usd_per_million
            + output_tokens * self.output_usd_per_million
        ) / 1_000_000


# Standard on-demand prices reviewed 2026-08-05. Unknown aliases safely fall back
# to an unpriced profile; callers can still select them explicitly.
DEFAULT_MODEL_PROFILES = (
    ModelProfile("openai", "gpt-5.6-sol", 1_050_000, 5.0, 30.0, "frontier"),
    ModelProfile("openai", "gpt-5.6-terra", 1_050_000, 2.5, 15.0, "balanced"),
    ModelProfile("openai", "gpt-5.6-luna", 1_050_000, 1.0, 6.0, "economy"),
    ModelProfile("openai", "gpt-5-mini", 400_000, 0.25, 2.0, "economy"),
    ModelProfile("openai", "gpt-5-nano", 400_000, 0.05, 0.40, "economy"),
    ModelProfile("openai", "gpt-5", 400_000, 1.25, 10.0, "frontier"),
    ModelProfile("anthropic", "haiku", 200_000, 0.80, 4.0, "economy"),
    ModelProfile("anthropic", "sonnet", 200_000, 3.0, 15.0, "balanced"),
    ModelProfile("anthropic", "opus", 200_000, 15.0, 75.0, "frontier"),
    ModelProfile("deepseek", "deepseek-v4-flash", 1_000_000, 0.14, 0.28, "economy"),
    ModelProfile("deepseek", "deepseek-v4-pro", 1_000_000, 0.435, 0.87, "balanced"),
)


class ModelRegistry:
    def __init__(self, profiles=DEFAULT_MODEL_PROFILES):
        self._profiles = list(profiles)

    def register(self, profile: ModelProfile) -> None:
        self._profiles.insert(0, profile)

    def resolve(self, provider: str, model: str) -> ModelProfile:
        provider_key = provider.lower()
        model_key = model.lower()
        candidates = [
            profile
            for profile in self._profiles
            if profile.provider == provider_key and profile.pattern in model_key
        ]
        if candidates:
            return max(candidates, key=lambda profile: len(profile.pattern))
        return ModelProfile(provider_key, model, 128_000, None, None, "unknown")


def parse_model_reference(reference: str, default_provider: str) -> tuple[str, str]:
    """Parse `provider:model` or use the main provider for a bare model name."""
    if ":" in reference:
        provider, model = reference.split(":", 1)
        if provider and model:
            return provider.lower(), model
    return default_provider.lower(), reference
