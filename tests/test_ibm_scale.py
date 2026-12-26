"""Motor DuckDB y modelo v4: equivalencia con pandas y que el modelo aprenda de verdad."""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from ibm_like import make_ibm_like  # noqa: E402


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    import ingest_ibm_aml as m

    from trama import ibm_duck as D
    from trama.config import load_config

    base = tmp_path_factory.mktemp("scale")
    make_ibm_like(base / "bronze" / "ibm_aml", n_accounts=12000, n_normal_tx=160000,
                  n_attempts=250, seed=9, days=10)
    cfg = load_config(overrides={
        "paths": {"bronze": str(base / "bronze"), "silver": str(base / "silver"),
                  "gold": str(base / "gold")},
        "ibm_aml": {"alert_budget_accounts": 300},
    })
    m.to_silver(cfg, "HI-Small")  # versión pandas
    con = D.connect(cfg)
    D.to_silver(cfg, "HI-Small", base / "bronze" / "ibm_aml", base / "duck",
                m.read_patterns(cfg, "HI-Small"), con)
    return {"cfg": cfg, "base": base, "con": con}


def test_duckdb_silver_equals_pandas(setup):
    b = setup["base"]
    p = pd.read_parquet(b / "silver" / "ibm_aml" / "HI-Small" / "relations.parquet")
    d = pd.read_parquet(b / "duck" / "relations.parquet")
    assert len(p) == len(d)
    assert p["split"].value_counts().to_dict() == d["split"].value_counts().to_dict()
    lp = pd.read_parquet(b / "silver" / "ibm_aml" / "HI-Small" / "labels.parquet").set_index("application_id").sort_index()
    ld = pd.read_parquet(b / "duck" / "labels.parquet").set_index("application_id").sort_index()
    assert lp.index.equals(ld.index)
    assert (lp["is_fraud"] == ld["is_fraud"]).all() and (lp["pattern"] == ld["pattern"]).all()


def test_duckdb_features_equal_pandas(setup):
    from trama import ibm_duck as D
    from trama import ibm_model as M

    b, cfg = setup["base"], setup["cfg"]
    rel = pd.read_parquet(b / "silver" / "ibm_aml" / "HI-Small" / "relations.parquet")
    (vs, ve), = M.make_windows(rel, cfg)["val"]
    fp = M.account_features(rel, vs, ve, cfg)
    fd = D.account_features(setup["con"], (b / "duck" / "relations.parquet").as_posix(), vs, ve, cfg)
    assert set(fp.index) == set(fd.index)
    fd = fd.loc[fp.index]
    for c in M.OWN_FEATURES + M.NETWORK_FEATURES + ["label"]:
        assert np.allclose(fp[c].astype(float), fd[c].astype(float), equal_nan=True), c


def test_model_v4_actually_learns(setup):
    from trama import ibm_scale as S

    b, cfg = setup["base"], setup["cfg"]
    labels = pd.read_parquet(b / "duck" / "labels.parquet")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = S.run(cfg, "HI-Small", (b / "duck" / "relations.parquet").as_posix(), labels,
                  log=lambda *a, **k: None)
    its = [d["iteraciones"] for d in m["decision_en_validacion"]["modelos"].values()]
    assert max(its) > 1, "la parada temprana volvió a cortar en la iteración 1"
    assert m["ventanas_entrenamiento"] >= 2


def test_unpatterned_diagnosis_runs(setup):
    from trama import ibm_unpatterned as U

    d = U.diagnose(setup["cfg"], setup["base"] / "duck", "val")
    feats = {r["señal"] for r in d["señales"]}
    assert set(U.NEW_FEATURES) <= feats
    assert all(0.5 <= r["AUC_sin_patron"] <= 1.0 for r in d["señales"]
               if r["AUC_sin_patron"] == r["AUC_sin_patron"])
