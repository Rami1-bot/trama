"""Índice de riesgo de la Fase 1: reglas explícitas y transparentes.

Es la línea base de TRAMA antes del modelo de ML (Fase 2). Cada señal va de 0 a 1:
  dispositivo compartido, referencias en círculo, ráfaga, GPS incoherente,
  identidad reciente y rareza de los vínculos.
Luego el filtro de legitimidad reduce el puntaje (pero no lo anula).

El resultado es un índice de PRIORIDAD para revisión, no una probabilidad de fraude.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

WEIGHTS = {
    "s_device": 25,
    "s_cycle": 15,
    "s_burst": 15,
    "s_geo": 15,
    "s_new": 15,
    "s_rarity": 15,
}
LEGIT_DISCOUNT = 0.6


def heuristic_score(features: pd.DataFrame) -> pd.DataFrame:
    f = features.copy()
    f["s_device"] = np.clip((f["max_ids_per_device"] - 1) / 3, 0, 1)
    f["s_cycle"] = f["ref_cycle"].astype(float)
    f["s_burst"] = np.where(f["n_apps"] >= 3, f["burst_share"], 0.0)
    f["s_geo"] = f["geo_mismatch_share"]
    f["s_new"] = f["new_identity_share"]
    f["s_rarity"] = f["rarity_norm"]
    raw = sum(f[k] * w for k, w in WEIGHTS.items())
    f["risk_raw"] = raw
    f["risk_index"] = (raw * (1 - LEGIT_DISCOUNT * f["legit_share"])).round(1)
    f["rank"] = f["risk_index"].rank(ascending=False, method="first").astype(int)
    return f.sort_values("rank")


def top_signals(row: pd.Series, n: int = 3) -> list[str]:
    """Las n señales que más aportaron al puntaje de un caso."""
    contrib = {k: row[k] * w for k, w in WEIGHTS.items()}
    return [k for k, v in sorted(contrib.items(), key=lambda x: -x[1])[:n] if v > 0]
