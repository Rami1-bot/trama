"""Comparación contra la regla base de coincidencia directa.

Regla base: alerta a toda solicitud que comparta teléfono, dispositivo o dirección con otra.
TRAMA: alerta a las solicitudes de los K casos con mayor índice de riesgo.
"""

from __future__ import annotations

import pandas as pd

HARD_INNOCENTS = {"family", "market", "guarantor", "institutional"}


def baseline_alerts(links: pd.DataFrame) -> set[str]:
    shared = links.groupby(["attr_type", "attr_key"])["application_id"].transform("nunique") >= 2
    return set(links.loc[shared, "application_id"])


def _app_metrics(alerted: set[str], labels: pd.DataFrame) -> dict:
    lab = labels.set_index("application_id")
    fraud = set(lab.index[lab["is_fraud"] == 1])
    hard = set(lab.index[lab["pattern"].isin(HARD_INNOCENTS)])
    tp = len(alerted & fraud)
    out = {
        "applications_alerted": len(alerted),
        "true_positives": tp,
        "precision": round(tp / len(alerted), 4) if alerted else 0.0,
        "recall": round(tp / len(fraud), 4) if fraud else 0.0,
        "hard_innocents_alerted": len(alerted & hard),
        "false_positives": len(alerted - fraud),
    }
    for pattern in ["fraud_ring", "facade_ring"]:
        ids = set(lab.index[lab["pattern"] == pattern])
        out[f"recall_{pattern}"] = round(len(alerted & ids) / len(ids), 4) if ids else None
    return out


def evaluate(scored_cases: pd.DataFrame, case_members: pd.DataFrame, links: pd.DataFrame,
             labels: pd.DataFrame, top_k: int) -> dict:
    base = baseline_alerts(links)
    top = scored_cases.nsmallest(top_k, "rank")
    trama = set(case_members[case_members["case_id"].isin(top["case_id"])]["application_id"])

    m_base = _app_metrics(base, labels)
    m_trama = _app_metrics(trama, labels)
    m_trama["cases_alerted"] = int(len(top))
    m_trama["precision_at_k_cases"] = round(float(top["is_fraud_case"].mean()), 4)

    reduction = 1 - (m_trama["applications_alerted"] / m_base["applications_alerted"]) \
        if m_base["applications_alerted"] else 0.0
    return {
        "top_k_cases": top_k,
        "baseline_rule": m_base,
        "trama_phase1": m_trama,
        "alert_reduction_vs_baseline": round(reduction, 4),
        "n_cases": int(len(scored_cases)),
        "n_fraud_cases": int(scored_cases["is_fraud_case"].sum()),
    }
