"""Paquete de red para la app: consistencia de nodos, relaciones, prioridades y comunidades."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from ibm_like import make_ibm_like  # noqa: E402


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    import ingest_ibm_aml as m

    from trama import ibm_duck as D
    from trama.config import load_config
    from trama.ibm_graphpack import build_graph_pack

    base = tmp_path_factory.mktemp("gp")
    make_ibm_like(base / "bronze" / "ibm_aml", n_accounts=8000, n_normal_tx=100000,
                  n_attempts=200, seed=3, days=10)
    cfg = load_config(overrides={"paths": {"bronze": str(base / "bronze"),
                                           "silver": str(base / "silver"), "gold": str(base / "gold")}})
    sdir = base / "duck"
    con = D.connect(cfg)
    D.to_silver(cfg, "HI-Small", base / "bronze" / "ibm_aml", sdir, m.read_patterns(cfg, "HI-Small"), con)
    # Puntajes simulados: el lavado puntúa algo más alto (no importa el modelo para esta prueba)
    rel = pd.read_parquet(sdir / "relations.parquet")
    t = rel[rel["split"] == "test"]
    accs = pd.Index(pd.unique(pd.concat([t["application_id"], t["related_application_id"]])))
    lab = pd.read_parquet(sdir / "labels.parquet").set_index("application_id")
    y = lab["is_fraud"].reindex(accs).fillna(0).astype(int)
    rng = np.random.default_rng(0)
    s = pd.DataFrame({"label": y, "pattern": lab["pattern"].reindex(accs).fillna("normal"),
                      "score_modelo": rng.random(len(accs)) * 0.5 + y * 0.4})
    s["score_solo_cuenta"] = s["score_modelo"]
    s["score_regla"] = s["score_modelo"]
    mdir = base / "model"
    mdir.mkdir()
    s.to_parquet(mdir / "test_scores.parquet")
    out = base / "pack"
    build_graph_pack(cfg, sdir, mdir, out, n_top=50, n_missed=20, n_normal=20, alert_budget=200,
                     log=lambda *a: None)
    return out, s


def test_edges_reference_known_nodes(pack):
    out, _ = pack
    nodes = pd.read_parquet(out / "nodes.parquet")
    edges = pd.read_parquet(out / "edges.parquet")
    known = set(nodes["acc"])
    assert len(edges) > 0
    assert set(edges["src"]) <= known and set(edges["dst"]) <= known
    egos = pd.read_parquet(out / "egos.parquet")
    assert set(egos["acc"]) <= known
    assert (egos["vecinos_mostrados"] <= egos["vecinos_total"]).all()


def test_priorities_follow_ranking(pack):
    out, s = pack
    summ = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    p = {r["prioridad"]: r["cuentas"] for r in summ["prioridades"]}
    assert p["critica"] == 100 and p["alta"] == 1900
    assert sum(p.values()) == len(s)


def test_communities_are_consistent(pack):
    out, _ = pack
    c = pd.read_parquet(out / "communities.parquet")
    m = pd.read_parquet(out / "community_members.parquet")
    assert set(m["comunidad"]) == set(c["comunidad"])
    assert (c["alertas"] >= 2).all() and (c["tamano"] >= 3).all()
    sizes = m.groupby("comunidad").size()
    assert (sizes.reindex(c["comunidad"]).to_numpy() == c["tamano"].to_numpy()).all()
