"""YAML config loading. Overrides are merged onto default.yaml, and unknown keys are errors."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def merge(base: dict, override: dict, path: str = "") -> dict:
    out = dict(base)
    for key, value in override.items():
        if key not in base:
            raise KeyError(f"unknown config key: {path}{key}")
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise TypeError(f"config key {path}{key} must be a mapping")
            out[key] = merge(base[key], value, f"{path}{key}.")
        else:
            out[key] = value
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    cfg = yaml.safe_load((ROOT / "configs/default.yaml").read_text(encoding="utf-8"))
    if path:
        extra = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        cfg = merge(cfg, extra)
    return merge(cfg, overrides or {})


def resolve(path: str | Path) -> Path:
    """Relative paths in configs are relative to the repository root."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path
