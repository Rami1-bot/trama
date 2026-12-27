"""Protocolo de entrenamiento: la validación se divide en dos mitades que no se mezclan."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from ibm_like import make_ibm_like  # noqa: E402


@pytest.fixture(scope="module")
def sets(tmp_path_factory):
    import ingest_ibm_aml as m

    from trama import ibm_duck as D
    from trama import ibm_train as T
    from trama.config import load_config

    base = tmp_path_factory.mktemp("train")
    make_ibm_like(base / "bronze" / "ibm_aml", n_accounts=12000, n_normal_tx=160000,
                  n_attempts=250, seed=5, days=10)
    cfg = load_config(overrides={
        "paths": {"bronze": str(base / "bronze"), "silver": str(base / "silver"),
                  "gold": str(base / "gold")},
        "ibm_aml": {"alert_budget_accounts": 300},
    })
    con = D.connect(cfg)
    D.to_silver(cfg, "HI-Small", base / "bronze" / "ibm_aml", base / "duck",
                m.read_patterns(cfg, "HI-Small"), con)
    rel = (base / "duck" / "relations.parquet").as_posix()
    return cfg, T.build_sets(cfg, rel, 0.25, log=lambda *a: None)


def test_validation_halves_are_disjoint_and_complete(sets):
    _, s = sets
    stop, dec = set(s["val_stop"].index), set(s["val_dec"].index)
    assert stop and dec and not (stop & dec)
    assert stop | dec == set(s["val"].index)
    assert s["val_dec_raw"].index.equals(s["val_dec"].index)


def test_early_stopping_only_sees_stop_half(sets, monkeypatch):
    from trama import ibm_model as M
    from trama import ibm_train as T

    cfg, s = sets
    seen = {}
    real = M.train_lgbm

    def spy(train, val, *a, **k):
        seen["val"] = set(val.index)
        return real(train, val, *a, **k)

    monkeypatch.setattr(M, "train_lgbm", spy)
    T.fit(s, {"n_estimators": 50, "neg": 0.10}, T.FEATURES, cfg["seed"])
    assert seen["val"] == set(s["val_stop"].index)
    assert not (seen["val"] & set(s["val_dec"].index))


def test_choose_config_decides_on_decision_half(sets):
    from trama import ibm_train as T

    cfg, s = sets
    cands = {"base": {"n_estimators": 60, "neg": 0.10}, "grande": {"n_estimators": 200, "neg": 0.25}}
    out = T.choose_config(cfg, s, cands, log=lambda *a: None)
    assert out["elegida"] in cands
    assert bool(out["tabla"].loc["base", "adoptable"])
    assert out["tabla"]["precision_val"].between(0, 1).all()
