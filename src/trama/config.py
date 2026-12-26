"""Carga de configuración: base.yaml + perfil de país."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


def _deep_update(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_update(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict[str, Any]:
    """Lee la configuración base, aplica overrides y agrega el perfil de país en cfg['country_profile']."""
    path = Path(path) if path else CONFIG_DIR / "base.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if overrides:
        cfg = _deep_update(cfg, overrides)

    country_file = CONFIG_DIR / "countries" / f"{cfg['country']}.yaml"
    with open(country_file, encoding="utf-8") as f:
        cfg["country_profile"] = yaml.safe_load(f)

    # Rutas absolutas a partir de la raíz del proyecto (salvo que ya lo sean).
    for layer, p in cfg["paths"].items():
        p = Path(p)
        cfg["paths"][layer] = p if p.is_absolute() else PROJECT_ROOT / p
    return cfg
