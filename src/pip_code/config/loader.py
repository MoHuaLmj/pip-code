from pathlib import Path
from pip_code.config.model import PipConfig

try:
    import tomllib
except ImportError:
    import tomli as tomllib  # type: ignore[no-redef]


def _load_toml(path: Path) -> dict:
    if path.exists():
        with open(path, "rb") as f:
            return tomllib.load(f)
    return {}


def _deep_merge(base: dict, override: dict) -> dict:
    result = dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(
    project_root: Path,
    user_config_path: Path | None = None,
) -> PipConfig:
    user_data = _load_toml(user_config_path) if user_config_path else {}
    project_data = _load_toml(project_root / "pip.toml")
    merged = _deep_merge(user_data, project_data)
    return PipConfig(**merged)
