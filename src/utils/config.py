from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def deep_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_update(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def load_config(config: str | Path | dict[str, Any]) -> dict[str, Any]:
    if isinstance(config, dict):
        return deepcopy(config)
    path = Path(config)
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    base_key = "base_config"
    if base_key in data:
        base_path = Path(data.pop(base_key))
        if not base_path.is_absolute():
            base_path = path.parent / base_path
        data = deep_update(load_config(base_path), data)
    return data


def get_section(config: dict[str, Any], name: str) -> dict[str, Any]:
    value = config.get(name, {})
    return value if isinstance(value, dict) else {}
