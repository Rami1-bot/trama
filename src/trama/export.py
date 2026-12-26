"""Gold → JSON para la web (Next.js) y la API.

Exporta los casos priorizados con su ficha y el subgrafo de cada caso, listo para dibujar
con Sigma.js o Cytoscape.js.
"""

from __future__ import annotations

import pandas as pd

from .scoring import top_signals

SIGNAL_LABELS = {
    "s_device": "Dispositivo compartido por varias identidades",
    "s_cycle": "Referencias en círculo",
    "s_burst": "Ráfaga de solicitudes en pocos días",
    "s_geo": "Ubicación GPS lejos de la dirección declarada",
    "s_new": "Teléfono o dispositivo de creación reciente",
    "s_rarity": "Vínculos poco comunes en su contexto",
}


def case_subgraph(case_id: str, case_members: pd.DataFrame, edges: pd.DataFrame,
                  relations: pd.DataFrame) -> dict:
    members = set(case_members.loc[case_members["case_id"] == case_id, "application_id"])
    ce = edges[edges["application_id"].isin(members)]
    shared = ce.groupby(["attr_type", "attr_key"])["application_id"].transform("nunique") >= 2
    ce = ce[shared]
    nodes = [{"id": f"app:{a}", "type": "application", "label": a} for a in sorted(members)]
    for (t, k), grp in ce.groupby(["attr_type", "attr_key"]):
        nodes.append({"id": f"attr:{t}:{k}", "type": t, "label": t,
                      "is_hub": bool(grp["is_hub"].iat[0]), "is_market": bool(grp["is_market"].iat[0])})
    links = [{"source": f"app:{r.application_id}", "target": f"attr:{r.attr_type}:{r.attr_key}",
              "weight": round(float(r.weight), 3), "kind": r.attr_type} for r in ce.itertuples()]
    rel = relations[relations["application_id"].isin(members)
                    & relations["related_application_id"].isin(members)]
    links += [{"source": f"app:{r.application_id}", "target": f"app:{r.related_application_id}",
               "weight": round(float(r.weight), 3), "kind": r.rel_type} for r in rel.itertuples()]
    return {"nodes": nodes, "links": links}


def export_cases(scored: pd.DataFrame, case_members: pd.DataFrame, edges: pd.DataFrame,
                 relations: pd.DataFrame, top_k: int) -> list[dict]:
    out = []
    for row in scored.nsmallest(top_k, "rank").itertuples(index=False):
        r = pd.Series(row._asdict())
        out.append({
            "case_id": r["case_id"],
            "rank": int(r["rank"]),
            "risk_index": float(r["risk_index"]),
            "risk_note": "Índice de prioridad para revisión, no probabilidad de fraude.",
            "n_apps": int(r["n_apps"]),
            "total_amount": float(r["total_amount"]),
            "top_signals": [SIGNAL_LABELS[s] for s in top_signals(r)],
            "legitimacy": {
                "family": bool(r["family_flag"]),
                "market": bool(r["market_flag"]),
                "guarantor": bool(r["guarantor_flag"]),
                "legit_share": round(float(r["legit_share"]), 2),
            },
            "status": "pendiente",
            "graph": case_subgraph(r["case_id"], case_members, edges, relations),
        })
    return out
