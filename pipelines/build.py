"""Paso 3: Silver → Gold.

Construye el grafo con pesos por rareza, detecta comunidades (casos), calcula variables y
legitimidad, asigna el índice de riesgo de la Fase 1 y lo compara con la regla base.
Uso:  python pipelines/build.py
"""

from __future__ import annotations

from ingest import cli_config

from trama.evaluation import evaluate
from trama.export import export_cases
from trama.features import build_case_features
from trama.graph import build_graph, detect_communities, score_links, score_relations
from trama.io import read_table, write_json, write_table
from trama.scoring import heuristic_score

SILVER_TABLES = ["applications", "links", "relations", "labels", "markets"]


def main(cfg: dict) -> dict:
    s = {name: read_table(cfg, "silver", name) for name in SILVER_TABLES}
    n_apps = len(s["applications"])

    edges = score_links(s["links"], s["markets"], n_apps, cfg)
    relations = score_relations(s["relations"], n_apps)
    g = build_graph(edges, relations)
    case_members, method = detect_communities(g, cfg["pipeline"]["leiden_resolution"], cfg["seed"])

    features = build_case_features(case_members, s["applications"], edges, relations,
                                   s["labels"], cfg)
    scored = heuristic_score(features)
    top_k = cfg["evaluation"]["top_k_cases"]
    metrics = evaluate(scored, case_members, s["links"], s["labels"], top_k)
    metrics["community_method"] = method
    metrics["graph"] = {"nodes": g.vcount(), "edges": g.ecount()}

    write_table(edges, cfg, "gold", "edges")
    write_table(relations, cfg, "gold", "relations")
    write_table(case_members, cfg, "gold", "case_members")
    write_table(scored, cfg, "gold", "cases_scored")
    write_json(metrics, cfg, "gold", "metrics")
    write_json(export_cases(scored, case_members, edges, relations, top_k), cfg, "gold", "web/cases")

    b, t = metrics["baseline_rule"], metrics["trama_phase1"]
    print(f"[gold] grafo {g.vcount()} nodos / {g.ecount()} aristas · {len(scored)} casos ({method})")
    print(f"       Regla base : {b['applications_alerted']:>5} alertas · precisión {b['precision']:.1%}"
          f" · recall {b['recall']:.1%} · inocentes difíciles alertados {b['hard_innocents_alerted']}")
    print(f"       TRAMA F1   : {t['applications_alerted']:>5} alertas · precisión {t['precision']:.1%}"
          f" · recall {t['recall']:.1%} · inocentes difíciles alertados {t['hard_innocents_alerted']}")
    print(f"       Fraude oculto (holdout) detectado: {t['recall_facade_ring']:.1%}"
          f" · reducción de alertas: {metrics['alert_reduction_vs_baseline']:.1%}")
    return metrics


if __name__ == "__main__":
    main(cli_config())
