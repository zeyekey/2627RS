"""Load YAML settings and resolve project paths; input is a config file path."""

from pathlib import Path
from typing import Any


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Read settings and resolve every configured path relative to the project root."""
    import yaml

    path = Path(config_path).resolve()
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}

    # configs/default.yaml → parent.parent is the project root
    project_root = path.parent.parent
    path_settings = config.get("paths", {})

    def resolve(value: str | Path, base: Path) -> Path:
        configured_path = Path(value)
        return configured_path.resolve() if configured_path.is_absolute() else (base / configured_path).resolve()

    if "data_dir" in path_settings:
        path_settings["data_dir"] = resolve(path_settings["data_dir"], project_root)
    data_root = path_settings.get("data_dir", project_root)
    for key, value in list(path_settings.items()):
        if key == "data_dir":
            continue
        base = data_root if key in {"transactions_file", "articles_file", "images_dir"} else project_root
        path_settings[key] = resolve(value, base)
    config["project_root"] = project_root
    return config
