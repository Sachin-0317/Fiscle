"""Loaders for the locked schema and the project settings."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "configs"


def _load_yaml(name: str) -> dict[str, Any]:
    with (CONFIG_DIR / name).open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_schema() -> dict[str, Any]:
    """Return the locked field schema from configs/schema.yaml."""
    return _load_yaml("schema.yaml")


def load_settings() -> dict[str, Any]:
    """Return tolerances, paths and model names from configs/settings.yaml."""
    return _load_yaml("settings.yaml")


def all_fields(schema: dict[str, Any] | None = None) -> list[str]:
    """Flat list of every extractable field name, in schema order."""
    s = schema or load_schema()
    return [*s["header"], *s["line_item"], *s["tax_and_totals"]]
