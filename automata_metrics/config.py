"""Configuration: method constants plus one fixed specification per task.

``configs/default.yaml`` holds the method constants and ``tasks.default``;
every ``configs/tasks/<task>.yaml`` is merged into ``tasks.<task>``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
DEFAULT_CONFIG_PATH = CONFIG_DIR / "default.yaml"


def deep_update(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into ``base`` and return ``base``."""
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = value
    return base


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, Mapping):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return dict(data)


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load a config file and the task specifications next to it.

    Task files are read from ``<config dir>/<tasks_dir>`` (default ``tasks``).
    """
    path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    cfg = _read_yaml(path)
    tasks_dir = path.parent / str(cfg.pop("tasks_dir", "tasks"))
    cfg.setdefault("tasks", {})
    if tasks_dir.is_dir():
        for task_file in sorted(tasks_dir.glob("*.yaml")):
            cfg["tasks"].setdefault(task_file.stem, {})
            deep_update(cfg["tasks"][task_file.stem], _read_yaml(task_file))
    return cfg
