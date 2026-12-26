"""Silver → grafo: peso por rareza de cada vínculo.

Grafo bipartito: nodos de solicitud (app:S000123) y nodos de dato (attr:phone:ph_xxx).
Además, aristas directas entre solicitudes por referencias y avales.

Rareza (tipo IDF):  rareza = log(N / solicitudes que usan ese dato)
  - Un dato común (muchas solicitudes) pesa poco; uno raro pesa mucho.
  - Si un dato aparece en muchas solicitudes de varias zonas, se trata como institucional
    (central telefónica, sucursal) y su peso se reduce casi a cero.
"""

from __future__ import annotations

import math

import igraph as ig
import pandas as pd


def score_links(links: pd.DataFrame, markets: pd.DataFrame, n_apps: int, cfg: dict) -> pd.DataFrame:
    """Devuelve los vínculos útiles (datos compartidos por 2+ solicitudes) con su peso."""
    p = cfg["pipeline"]
    stats = (links.groupby(["attr_type", "attr_key"])
             .agg(degree=("application_id", "nunique"), n_districts=("district", "nunique"))
             .reset_index())
    stats["rarity"] = [math.log(n_apps / d) for d in stats["degree"]]
    stats["is_hub"] = (stats["degree"] > p["hub_degree_threshold"]) & (
        stats["n_districts"] >= p["hub_min_districts"])
    market_keys = set(markets["addr_key"])
    stats["is_market"] = (stats["attr_type"] == "business_address") & stats["attr_key"].isin(market_keys)
    stats["weight"] = stats["rarity"] * stats["is_hub"].map({True: p["hub_weight_factor"], False: 1.0})

    shared = stats[stats["degree"] >= 2]
    edges = links.merge(shared, on=["attr_type", "attr_key"], how="inner")
    return edges[["application_id", "attr_type", "attr_key", "degree", "n_districts",
                  "rarity", "is_hub", "is_market", "weight"]].drop_duplicates(
        ["application_id", "attr_type", "attr_key"])


def score_relations(relations: pd.DataFrame, n_apps: int) -> pd.DataFrame:
    """Peso de referencias y avales: una persona citada por muchos pesa menos."""
    rel = relations.copy()
    indeg = rel.groupby("related_application_id")["application_id"].nunique()
    rel["in_degree"] = rel["related_application_id"].map(indeg)
    rel["weight"] = [math.log(n_apps / (d + 1)) for d in rel["in_degree"]]
    return rel


def build_graph(edges: pd.DataFrame, relations: pd.DataFrame) -> ig.Graph:
    attr_nodes = ("attr:" + edges["attr_type"] + ":" + edges["attr_key"]).tolist()
    app_nodes_a = ("app:" + edges["application_id"]).tolist()
    rel_src = ("app:" + relations["application_id"]).tolist()
    rel_dst = ("app:" + relations["related_application_id"]).tolist()

    tuples = list(zip(app_nodes_a, attr_nodes, edges["weight"].tolist()))
    tuples += list(zip(rel_src, rel_dst, relations["weight"].tolist()))
    g = ig.Graph.TupleList(tuples, directed=False, weights=True)
    g.simplify(combine_edges={"weight": "sum"})
    return g
