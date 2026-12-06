"""Load configs/config.yaml into a simple object.

Usage:
    cfg = load_config()
    cfg.forecast.horizon_weeks  -> 4
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "config.yaml"


def _to_namespace(obj):
    """Turn nested dicts into objects so we can write cfg.data.raw_dir."""
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _to_namespace(v) for k, v in obj.items()})
    return obj


def load_config(path: str | Path | None = None) -> SimpleNamespace:
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    cfg = _to_namespace(raw)

    # Make data paths absolute (relative to the project root).
    for key in ("raw_dir", "processed_dir", "output_dir"):
        p = Path(getattr(cfg.data, key))
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        setattr(cfg.data, key, p)

    uri = cfg.mlflow.tracking_uri
    if uri.startswith("sqlite:///") and not uri.startswith("sqlite:////"):
        cfg.mlflow.tracking_uri = f"sqlite:///{PROJECT_ROOT / uri.removeprefix('sqlite:///')}"

    validate_config(cfg)
    return cfg


def validate_config(cfg: SimpleNamespace) -> None:
    """Stop early if a setting would cause data leakage."""
    h = cfg.forecast.horizon_weeks
    if cfg.forecast.min_lag < h:
        raise ValueError(
            f"min_lag ({cfg.forecast.min_lag}) must be >= horizon_weeks ({h}). "
            "Otherwise the model would use sales we do not know yet."
        )
    if min(cfg.forecast.lags) < cfg.forecast.min_lag:
        raise ValueError("Every lag must be >= min_lag.")
