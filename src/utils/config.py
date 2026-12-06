"""YAML configuration loader anchored to ``PATHS.configs``."""

from typing import Any, Dict

import yaml

from src.utils.paths import PATHS


def load_config(yaml_name: str) -> Dict[str, Any]:
    """Load a YAML configuration file from ``PATHS.configs / yaml_name``."""
    cfg_path = PATHS.configs / yaml_name
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}
