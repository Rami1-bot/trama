"""Pruebas del flujo IBM AML con datos de formato idéntico (no requiere descargar nada)."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from ibm_like import make_ibm_like  # noqa: E402


@pytest.fixture(scope="module")
def ibm_run(tmp_path_factory):
    import ingest_ibm_aml as m

    from trama.config import load_config

    base = tmp_path_factory.mktemp("ibm")
    make_ibm_like(base / "bronze" / "ibm_aml", n_accounts=15000, n_normal_tx=150000,
                  n_attempts=150, seed=3)
    cfg = load_config(overrides={
        "paths": {"bronze": str(base / "bronze"), "silver": str(base / "silver"),
                  "gold": str(base / "gold")},
        "ibm_aml": {"alert_budget_accounts": 300},
    })
    m.to_silver(cfg, "HI-Small")
    metrics = m.build(cfg, "HI-Small")
    rel = pd.read_parquet(base / "silver" / "ibm_aml" / "HI-Small" / "relations.parquet")
    scored = pd.read_parquet(base / "gold" / "ibm_aml" / "HI-Small_test_communities.parquet")
    return {"metrics": metrics, "rel": rel, "scored": scored, "cfg": cfg}


def test_no_self_transfers(ibm_run):
    rel = ibm_run["rel"]
    assert (rel["application_id"] != rel["related_application_id"]).all()


def test_out_of_period_is_isolated(ibm_run):
    rel = ibm_run["rel"]
    oop = rel[rel["split"] == "out_of_period"]
    assert len(oop) > 0
    assert oop["timestamp"].min() > rel[rel["split"] != "out_of_period"]["timestamp"].max()


def test_splits_are_chronological(ibm_run):
    rel = ibm_run["rel"]
    assert rel[rel["split"] == "train"]["timestamp"].max() <= rel[rel["split"] == "val"]["timestamp"].min()
    assert rel[rel["split"] == "val"]["timestamp"].max() <= rel[rel["split"] == "test"]["timestamp"].min()


def test_index_does_not_use_labels(ibm_run):
    assert not {"is_laundering", "positive", "pattern"} & set(ibm_run["scored"].columns)


def test_hubs_detected_from_past(ibm_run):
    assert ibm_run["metrics"]["hubs"] > 0


def test_trama_beats_honest_rules(ibm_run):
    r = ibm_run["metrics"]["resultados"]
    honest = max(r["regla_mas_contrapartes"]["precision"], r["regla_mas_transferencias"]["precision"])
    assert r["TRAMA"]["precision"] > honest


def test_diagnosis_runs(ibm_run, tmp_path):
    from trama.config import load_config
    from trama.ibm_diagnose import diagnose

    rel = ibm_run["rel"]
    labels = pd.DataFrame({"application_id": pd.concat([rel["application_id"],
                                                        rel["related_application_id"]]).unique()})
    labels["pattern"] = "normal"
    d = diagnose(rel, labels, load_config(), "val")
    assert d["señales"] and "SIN explicación (queda)" in d["filtro_legitimidad"]


def test_model_v2_runs_without_label_leakage(ibm_run):
    import warnings

    import ingest_ibm_aml as m

    from trama import ibm_model as M

    assert "label" not in M.OWN_FEATURES + M.NETWORK_FEATURES
    assert not any("laund" in f or "ach" in f.lower() for f in M.OWN_FEATURES + M.NETWORK_FEATURES)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        metrics = m.model(ibm_run["cfg"], "HI-Small")
    r = metrics["resultados"]
    assert r["TRAMA v2 (cuenta + red)"]["precision"] > r["al azar"]["precision"]


def test_windows_do_not_overlap(ibm_run):
    from trama import ibm_model as M

    w = M.make_windows(ibm_run["rel"], ibm_run["cfg"])
    train_end = max(e for _, e in w["train"])
    assert train_end <= w["val"][0][0] <= w["val"][0][1] <= w["test"][0][0] + pd.Timedelta(seconds=1)


def test_v3_tunes_on_val_and_reports(ibm_run):
    import ingest_ibm_aml as m

    metrics = m.index_v3(ibm_run["cfg"], "HI-Small", "HI-Small")
    assert metrics["ajustado_en"].endswith("validación") and metrics["medido_en"].endswith("prueba")
    assert {"w_red", "w_monto"} <= set(metrics["pesos"])
    r = metrics["resultados"]
    v3 = next(k for k in r if "TRAMA v3" in k)
    assert r[v3]["precision"] > r["al azar"]["precision"]
    assert "mejora_minima_exigida" in metrics["pesos"]


def test_noise_is_not_adopted_as_improvement():
    from trama.ibm_index import min_gain

    # 8,0 % → 8,8 % con 2 000 alertas: la mejora (0,8 pts) es menor que el margen (≈1,7 pts)
    assert 0.008 < min_gain(0.08, 2000)
    # una mejora grande sí supera el margen
    assert 0.05 > min_gain(0.08, 2000)
