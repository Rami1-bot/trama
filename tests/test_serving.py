"""Servicio de la app: analizar una cuenta, ejemplos y simulador, con un modelo pequeño de prueba."""

import json

import numpy as np
import pandas as pd
import pytest

lgb = pytest.importorskip("lightgbm")


@pytest.fixture(scope="module")
def svc(tmp_path_factory):
    from trama import ibm_model as M
    from trama.serving import BINARY, TramaService

    d = tmp_path_factory.mktemp("model")
    feats = M.OWN_FEATURES + M.NETWORK_FEATURES
    rng = np.random.default_rng(0)
    n = 4000
    raw = pd.DataFrame(rng.gamma(2, 2, (n, len(feats))), columns=feats,
                       index=[f"acc_{i:05d}" for i in range(n)])
    for b in BINARY:
        raw[b] = rng.integers(0, 2, n)
    y = (raw["new_cp"] + rng.normal(0, 1, n) > 8).astype(int)
    ranked = raw.copy()
    for c in feats:
        if c not in BINARY:
            ranked[c] = raw[c].rank(pct=True)
    m = lgb.LGBMClassifier(n_estimators=30, verbose=-1).fit(ranked[feats], y)
    mo = lgb.LGBMClassifier(n_estimators=30, verbose=-1).fit(ranked[M.OWN_FEATURES], y)
    m.booster_.save_model(str(d / "trama_model.txt"))
    mo.booster_.save_model(str(d / "trama_model_solo_cuenta.txt"))
    raw[feats].quantile(np.linspace(0, 1, 1001)).to_parquet(d / "rank_reference.parquet")
    pd.DataFrame({"label": y, "pattern": np.where(y == 1, "CYCLE", "normal"),
                  "score_modelo": m.predict_proba(ranked[feats])[:, 1],
                  "score_solo_cuenta": mo.predict_proba(ranked[M.OWN_FEATURES])[:, 1],
                  "score_regla": ranked["new_cp"]}, index=raw.index).to_parquet(d / "test_scores.parquet")
    raw.assign(label=y, pattern=np.where(y == 1, "CYCLE", "normal")).to_parquet(d / "example_cases.parquet")
    (d / "metrics.json").write_text(json.dumps({
        "features": feats, "own_features": M.OWN_FEATURES, "presupuesto_alertas": 200,
        "dataset_examen": "prueba", "decision_en_validacion": {"oficial": "modelo (cuenta + red)"}}))
    return TramaService(d)


def test_analyze_ranks_risky_account_higher(svc):
    ex = svc.examples
    risky = ex.loc[ex["new_cp"].idxmax()]
    calm = ex.loc[ex["new_cp"].idxmin()]
    r1 = svc.analyze({f: risky[f] for f in svc.features})
    r2 = svc.analyze({f: calm[f] for f in svc.features})
    assert r1["modelo"]["score"] > r2["modelo"]["score"]
    assert r1["regla"]["posicion"] < r2["regla"]["posicion"]
    top = r1["shap"]["contribuciones"][0]
    assert {"feature", "label", "contribution"} <= set(top)


def test_analyze_requires_all_features(svc):
    with pytest.raises(ValueError):
        svc.analyze({"deg": 3})


def test_examples_match_their_kind(svc):
    for kind in ("alerta_correcta", "falsa_alarma", "lavado_escapado", "normal"):
        for e in svc.example_list(kind, n=5):
            assert e["label"] == (1 if kind in ("alerta_correcta", "lavado_escapado") else 0)


def test_simulate_is_consistent(svc):
    s = svc.simulate(200, cost_per_review=2, value_per_hit=100)
    m = s["metodos"]["modelo"]
    assert m["aciertos"] + m["falsas_alarmas"] == 200
    assert m["neto"] == pytest.approx(m["aciertos"] * 100 - 400)
    assert m["precision"] > s["metodos"]["azar"]["precision"]
    c = svc.curve(points=8)
    assert len(c["modelo"]["precision"]) == len(c["presupuestos"])
