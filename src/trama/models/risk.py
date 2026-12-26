"""FASE 2 · Modelo de riesgo: Isolation Forest (sin etiquetas) + LightGBM (con etiquetas) + SHAP.

Reglas para evitar trampas:
  - Las columnas de etiqueta (fraud_share, is_fraud_case, dominant_pattern, holdout) nunca son variables.
  - Los casos 'holdout' (fraude con domicilio fachada) NO se usan para entrenar: solo para evaluar.
  - Las variables de legitimidad solo pueden bajar el riesgo (se controla con monotonic constraints).

Instalar:  pip install -e ".[model]"
"""

from __future__ import annotations

import pandas as pd

from ..features import LABEL_COLUMNS

FEATURES = [
    "n_apps", "max_ids_per_device", "n_shared_attrs", "burst_share", "span_days", "ref_cycle",
    "ref_density", "mean_rarity", "max_rarity", "geo_mismatch_share", "new_identity_share",
    "total_amount", "legit_share", "family_flag", "market_flag", "guarantor_flag",
    "institutional_share",
]
# -1 = la variable solo puede bajar el riesgo (salvaguarda de las variables de legitimidad)
MONOTONE = {"legit_share": -1, "family_flag": -1, "market_flag": -1, "guarantor_flag": -1,
            "institutional_share": -1}


def anomaly_score(cases: pd.DataFrame, seed: int = 42) -> pd.Series:
    """Señal de anomalía sin etiquetas (0 = normal, 1 = muy atípico)."""
    from sklearn.ensemble import IsolationForest

    model = IsolationForest(n_estimators=300, contamination="auto", random_state=seed)
    model.fit(cases[FEATURES])
    raw = -model.score_samples(cases[FEATURES])
    return pd.Series((raw - raw.min()) / (raw.max() - raw.min() + 1e-9), index=cases.index)


def train_risk_model(cases: pd.DataFrame, seed: int = 42):
    """Entrena LightGBM solo con casos no reservados. Devuelve (modelo, X_test, y_test)."""
    import lightgbm as lgb
    from sklearn.model_selection import train_test_split

    assert not set(LABEL_COLUMNS) & set(FEATURES), "Fuga de etiqueta en las variables"
    train_pool = cases[~cases["holdout"]]
    X, y = train_pool[FEATURES], train_pool["is_fraud_case"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
    model = lgb.LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=5,
        class_weight="balanced", random_state=seed, verbose=-1,
        monotone_constraints=[MONOTONE.get(f, 0) for f in FEATURES],
    )
    model.fit(X_tr, y_tr)
    return model, X_te, y_te


def explain(model, X: pd.DataFrame) -> pd.DataFrame:
    """Contribución SHAP de cada variable para cada caso."""
    import shap

    values = shap.TreeExplainer(model).shap_values(X)
    if isinstance(values, list):  # versiones antiguas devuelven una lista por clase
        values = values[1]
    return pd.DataFrame(values, columns=X.columns, index=X.index)


def evaluate_holdout(model, cases: pd.DataFrame, threshold: float = 0.5) -> dict:
    """¿Detecta el fraude oculto que nunca vio al entrenar?"""
    hold = cases[cases["holdout"] & (cases["is_fraud_case"] == 1)]
    if hold.empty:
        return {"holdout_cases": 0}
    proba = model.predict_proba(hold[FEATURES])[:, 1]
    return {"holdout_cases": int(len(hold)), "holdout_detected": float((proba >= threshold).mean())}
