"""Seudonimización de identificadores antes del análisis."""

from __future__ import annotations

import hashlib
import os

import pandas as pd


def get_salt(cfg: dict) -> str:
    priv = cfg["privacy"]
    return os.environ.get(priv["hash_salt_env"], priv["hash_salt_default"])


def pseudonymize(value: str, salt: str, length: int = 16) -> str:
    """SHA-256 con sal, truncado. El mismo valor da siempre el mismo código."""
    digest = hashlib.sha256(f"{salt}|{value}".encode("utf-8")).hexdigest()
    return digest[:length]


def pseudonymize_series(s: pd.Series, salt: str, prefix: str = "") -> pd.Series:
    """Seudonimiza una columna. Calcula el hash una sola vez por valor distinto (rápido en millones
    de filas)."""
    valid = s.dropna()
    valid = valid[valid.astype(str) != ""]
    mapping = {v: prefix + pseudonymize(str(v), salt) for v in valid.unique()}
    return s.map(mapping)
