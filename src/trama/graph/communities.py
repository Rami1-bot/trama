"""Detección de comunidades: cada comunidad con 2+ solicitudes es un caso."""

from __future__ import annotations

import igraph as ig
import pandas as pd


def detect_communities(g: ig.Graph, resolution: float = 1.0,
                       seed: int = 42) -> tuple[pd.DataFrame, str]:
    """Leiden ponderado por rareza. Si leidenalg no está disponible, usa componentes conectados.

    Devuelve (tabla application_id → case_id, método usado).
    """
    try:
        import leidenalg as la

        part = la.find_partition(g, la.RBConfigurationVertexPartition, weights="weight",
                                 resolution_parameter=resolution, seed=seed)
        membership = part.membership
        method = "leiden"
    except ImportError:  # plan B
        membership = g.connected_components().membership
        method = "connected_components"

    nodes = pd.DataFrame({"node": g.vs["name"], "community": membership})
    apps = nodes[nodes["node"].str.startswith("app:")].copy()
    apps["application_id"] = apps["node"].str[4:]
    sizes = apps.groupby("community")["application_id"].transform("size")
    apps = apps[sizes >= 2]
    # Identificador de caso estable: ordenado por la primera solicitud del grupo.
    first = apps.groupby("community")["application_id"].transform("min")
    order = {c: i for i, c in enumerate(sorted(set(first)))}
    apps["case_id"] = [f"C{order[f] + 1:05d}" for f in first]
    return apps[["application_id", "case_id"]].reset_index(drop=True), method
