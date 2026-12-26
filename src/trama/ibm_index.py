"""TRAMA v3 para IBM AML: índice transparente basado en evidencia.

Por qué un índice y no un modelo: con una sola ventana de entrenamiento, LightGBM se detuvo en
la iteración 1 (no aprendió). La regla que salió del diagnóstico ("más contrapartes nuevas")
ganó a todo. v3 parte de esa regla y solo le agrega lo que mejora en VALIDACIÓN.

Índice = rango(contrapartes nuevas)
       + w_red   × rango(máximo de contrapartes nuevas entre mis contrapartes)   ← aporte de red
       + w_monto × rango(monto máximo de la cuenta)

  - Se usan RANGOS (percentiles dentro de la ventana), no valores: así el índice no se rompe
    cuando una ventana tiene muchas más cuentas que otra (lo que hundió al modelo).
  - w_red y w_monto se eligen en la validación de un dataset (HI-Small). Si no mejoran a la regla
    sola por MÁS que el margen de error, quedan en 0 (no se confunde suerte con mejora).
    Historia: sin esta condición se eligió w_red=0,5 y w_monto=0,25 por una mejora de 8,0 % a
    8,8 % en validación (ruido) y en LI-Small el índice cayó a 2,6 % frente a 6,3 % de la regla.
  - La medición final se hace UNA vez, en otro dataset (LI-Small), sin ajustar nada.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

GRID = [0.0, 0.25, 0.5, 1.0]


def components(f: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "base": f["new_cp"].rank(pct=True),
        "red": f["nb_max_new_cp"].rank(pct=True),
        "monto": np.maximum(f["log_max_out_amt"], f["log_max_in_amt"]).rank(pct=True),
        "desempate": f["deg"] / (f["deg"].max() + 1) * 1e-6,
    }, index=f.index)


def score(f: pd.DataFrame, w_red: float, w_monto: float) -> pd.Series:
    c = components(f)
    return c["base"] + w_red * c["red"] + w_monto * c["monto"] + c["desempate"]


def min_gain(p_base: float, budget: int, z: float = 1.96) -> float:
    """Mejora mínima para no confundir suerte con mejora: z × error estándar de la DIFERENCIA
    entre dos precisiones medidas con `budget` alertas cada una."""
    return z * float(np.sqrt(2 * p_base * (1 - p_base) / budget))


def tune(val: pd.DataFrame, budget: int) -> tuple[dict, pd.DataFrame]:
    """Elige pesos en la validación. Una combinación solo reemplaza a la regla sola si la supera
    por más que el margen de error. Devuelve (pesos elegidos, tabla de la búsqueda)."""
    rows = []
    for w_red, w_monto in itertools.product(GRID, GRID):
        top = score(val, w_red, w_monto).nlargest(budget).index
        rows.append({"w_red": w_red, "w_monto": w_monto,
                     "precision_val": round(float(val.loc[top, "label"].mean()), 4)})
    grid = pd.DataFrame(rows).sort_values("precision_val", ascending=False).reset_index(drop=True)
    base = float(grid[(grid["w_red"] == 0) & (grid["w_monto"] == 0)]["precision_val"].iat[0])
    best = grid.iloc[0]
    margin = min_gain(base, budget)
    gain = float(best["precision_val"]) - base
    info = {"precision_val_regla": base, "mejor_precision_val": float(best["precision_val"]),
            "mejor_w_red": float(best["w_red"]), "mejor_w_monto": float(best["w_monto"]),
            "mejora": round(gain, 4), "mejora_minima_exigida": round(margin, 4)}
    if gain <= margin:  # la mejora cabe dentro de lo que daría la suerte: se queda la regla
        return {"w_red": 0.0, "w_monto": 0.0, "adoptada": False, **info}, grid
    return {"w_red": float(best["w_red"]), "w_monto": float(best["w_monto"]),
            "adoptada": True, **info}, grid
