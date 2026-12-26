"""Lectura y escritura de las capas Bronze, Silver y Gold (Parquet)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def layer_path(cfg: dict, layer: str, name: str, ext: str = "parquet") -> Path:
    path = Path(cfg["paths"][layer]) / f"{name}.{ext}"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_table(df: pd.DataFrame, cfg: dict, layer: str, name: str) -> Path:
    path = layer_path(cfg, layer, name)
    df.to_parquet(path, index=False)
    return path


def read_table(cfg: dict, layer: str, name: str) -> pd.DataFrame:
    return pd.read_parquet(layer_path(cfg, layer, name))


def write_json(obj, cfg: dict, layer: str, name: str) -> Path:
    path = layer_path(cfg, layer, name, ext="json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)
    return path
