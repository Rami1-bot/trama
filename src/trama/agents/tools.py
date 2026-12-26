"""FASE 4 · Herramientas que los agentes usan para consultar el grafo (en lugar de inventar)."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from ..config import load_config


@lru_cache(maxsize=1)
def _cases() -> dict[str, dict]:
    cfg = load_config()
    path = Path(cfg["paths"]["gold"]) / "web" / "cases.json"
    with open(path, encoding="utf-8") as f:
        return {c["case_id"]: c for c in json.load(f)}


def get_case(case_id: str) -> dict:
    """Ficha y subgrafo de un caso."""
    return _cases()[case_id]


def graph_ids(case_id: str) -> set[str]:
    """Todos los IDs de nodos y aristas existentes en el subgrafo del caso."""
    g = get_case(case_id)["graph"]
    ids = {n["id"] for n in g["nodes"]}
    ids |= {f"{e['source']}->{e['target']}" for e in g["links"]}
    return ids


def shared_attributes(case_id: str) -> list[dict]:
    """Datos compartidos dentro del caso: tipo, cuántas solicitudes lo usan y si es institucional."""
    g = get_case(case_id)["graph"]
    degree: dict[str, int] = {}
    for e in g["links"]:
        if e["target"].startswith("attr:"):
            degree[e["target"]] = degree.get(e["target"], 0) + 1
    return [{"id": n["id"], "type": n["type"], "shared_by": degree.get(n["id"], 0),
             "is_hub": n.get("is_hub", False), "is_market": n.get("is_market", False)}
            for n in g["nodes"] if n["id"].startswith("attr:")]


def verify_fact_ids(case_id: str, evidence_ids: list[str]) -> bool:
    """Un hecho es válido solo si todas sus evidencias existen en el grafo del caso."""
    valid = graph_ids(case_id)
    return bool(evidence_ids) and all(e in valid for e in evidence_ids)
