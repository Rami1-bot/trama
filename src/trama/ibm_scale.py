"""TRAMA v4 para IBM AML a escala: el modelo con lo que le faltó a v2.

Qué falló en v2 (HI-Small) y cómo se corrige aquí:
  1. Una sola ventana de entrenamiento        → muchas ventanas que se solapan (cada 12 h)
  2. Periodos muy distintos (+50 % cuentas)   → variables en RANGOS dentro de cada ventana
  3. Se detuvo en la iteración 1               → no se adopta si aprende menos de 10 iteraciones
  4. Mejoras pequeñas que eran ruido           → solo se adopta si supera el margen de error
  5. No cabe en memoria                        → DuckDB + muestra de cuentas normales

Protocolo: todas las decisiones en VALIDACIÓN; la prueba se mide una sola vez. Si el modelo no
gana en validación con margen, el método oficial sigue siendo la regla de contrapartes nuevas.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from . import ibm_duck as D
from . import ibm_index as V3
from . import ibm_model as M

BINARY = {"no_history", "sends_and_receives", "hub_past", "merchant_past"}


def training_windows(bounds: dict, cfg: dict) -> list[tuple]:
    s = cfg["ibm_aml"]
    length = bounds["test"][1] - bounds["test"][0]
    step = pd.Timedelta(hours=s["scale"]["step_hours"])
    start = min(a for a, _ in bounds.values())
    min_hist = pd.Timedelta(days=s["model"]["min_history_days"])
    out, end = [], bounds["val"][0]
    while end - length >= start + min_hist:
        out.append((end - length, end))
        end -= step
    return out


def to_ranks(f: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Rango (percentil) de cada variable DENTRO de su ventana: no importa si una ventana tiene
    el doble de cuentas, 'estar en el 1 % más alto' significa lo mismo."""
    out = f[features].copy()
    for c in features:
        if c not in BINARY:
            out[c] = out[c].rank(pct=True)
    return out.astype("float32").assign(label=f["label"].values)


def _rule(f: pd.DataFrame) -> pd.Series:
    return V3.score(f, 0, 0)  # contrapartes nuevas (desempate por número de contrapartes)


def run(cfg: dict, size: str, rel_path: str, labels: pd.DataFrame, log=print) -> dict:
    t0 = time.time()
    p = cfg["ibm_aml"]
    budget, seed = p["alert_budget_accounts"], cfg["seed"]
    full = M.OWN_FEATURES + M.NETWORK_FEATURES
    con = D.connect(cfg)
    bounds = D.split_bounds(con, rel_path)
    wins = training_windows(bounds, cfg)
    log(f"Ventanas de entrenamiento: {len(wins)} (una cada {p['scale']['step_hours']} h, "
        f"duración {bounds['test'][1] - bounds['test'][0]})")

    # ---- entrenamiento: muchas ventanas, todas las de lavado + muestra de las normales
    parts = []
    for i, (ws, we) in enumerate(wins, 1):
        f = D.account_features(con, rel_path, ws, we, cfg)
        r = to_ranks(f, full)
        neg = r[r["label"] == 0].sample(frac=p["scale"]["negative_sample"], random_state=seed + i)
        parts.append(pd.concat([r[r["label"] == 1], neg]))
        log(f"  ventana {i}/{len(wins)}: {len(f):,} cuentas · {int(f['label'].sum()):,} con lavado")
    train = pd.concat(parts, ignore_index=True)
    del parts

    one_sec = pd.Timedelta(seconds=1)
    val_raw = D.account_features(con, rel_path, bounds["val"][0], bounds["val"][1] + one_sec, cfg)
    val = to_ranks(val_raw, full)
    log(f"Entrenamiento: {len(train):,} filas ({int(train['label'].sum()):,} con lavado) · "
        f"validación: {len(val):,} cuentas ({int(val['label'].sum()):,})")

    models = {"modelo (cuenta + red)": (M.train_lgbm(train, val, full, seed), full),
              "modelo (solo cuenta)": (M.train_lgbm(train, val, M.OWN_FEATURES, seed),
                                       M.OWN_FEATURES)}

    # ---- decisión en validación
    y_val = val_raw["label"]
    rule_val = M.precision_at_budget(_rule(val_raw), y_val, budget)["precision"]
    margin = V3.min_gain(rule_val, budget)
    decision = {"regla_val": rule_val, "margen": round(margin, 4), "modelos": {}}
    best_name, best_prec = None, rule_val
    for name, (mdl, feats) in models.items():
        prec = M.precision_at_budget(pd.Series(mdl.predict_proba(val[feats])[:, 1],
                                               index=val_raw.index), y_val, budget)["precision"]
        it = int(mdl.best_iteration_ or 0)
        ok = it >= p["scale"]["min_best_iteration"] and prec - rule_val > margin
        decision["modelos"][name] = {"precision_val": prec, "iteraciones": it, "supera": ok}
        if ok and prec > best_prec:
            best_name, best_prec = name, prec
    decision["oficial"] = best_name or "regla: más contrapartes nuevas"
    log(f"\n[validación] regla {rule_val:.1%} · mejora mínima exigida {margin:.1%}")
    for name, d in decision["modelos"].items():
        log(f"  {name:<24} {d['precision_val']:.1%} · {d['iteraciones']} iteraciones · "
            + ("SUPERA a la regla" if d["supera"] else "no supera a la regla"))
    log(f"  → método oficial: {decision['oficial']}")
    del train, val

    # ---- prueba: una sola vez
    test_raw = D.account_features(con, rel_path, bounds["test"][0], bounds["test"][1] + one_sec, cfg)
    test = to_ranks(test_raw, full)
    y = test_raw["label"]
    ach = con.execute(f"""SELECT acc, count(*) n FROM (
        SELECT application_id acc FROM read_parquet('{rel_path}') WHERE split='test' AND rel_type='ACH'
        UNION ALL SELECT related_application_id FROM read_parquet('{rel_path}')
          WHERE split='test' AND rel_type='ACH') GROUP BY acc""").df().set_index("acc")["n"]
    rng = np.random.default_rng(seed)
    scores = {name: pd.Series(mdl.predict_proba(test[feats])[:, 1], index=test_raw.index)
              for name, (mdl, feats) in models.items()}
    scores |= {
        "regla: más contrapartes nuevas": _rule(test_raw),
        "regla: más contrapartes": test_raw["deg"].astype(float),
        "regla: más transferencias": (test_raw["n_tx_out"] + test_raw["n_tx_in"]).astype(float),
        "regla: más ACH (artefacto)": ach.reindex(test_raw.index).fillna(0).astype(float),
        "al azar": pd.Series(rng.random(len(test_raw)), index=test_raw.index),
    }
    results = {k: M.precision_at_budget(v, y, budget) for k, v in scores.items()}

    official = scores[decision["oficial"]]
    top = official.nlargest(budget).index
    lab = labels.set_index("application_id")["pattern"]
    pos = test_raw[y == 1][[]].copy()
    pos["pattern"] = lab.reindex(pos.index).fillna("laundering_other").replace(
        "normal", "laundering_other")
    by_pattern = pos.assign(hit=pos.index.isin(top)).groupby("pattern")["hit"].mean() \
        .sort_values(ascending=False).round(3)
    shap_top = {}
    if best_name:
        mdl, feats = models[best_name]
        shap_top = M.shap_importance(mdl, test[feats]).head(10).round(4).to_dict()

    return {"dataset": size, "presupuesto_alertas": budget, "ventanas_entrenamiento": len(wins),
            "decision_en_validacion": decision, "cuentas_prueba": int(len(test_raw)),
            "cuentas_con_lavado_prueba": int(y.sum()), "resultados": results,
            "recall_por_patron_oficial": by_pattern.to_dict(), "importancia_shap": shap_top,
            "segundos": round(time.time() - t0, 1)}


# --------------------------------------------------------------------------- v5: decisión solo en validación

V5_EXTRA = ["age_days", "active_days"]  # del diagnóstico del lavado sin patrón (sin artefactos)


def compare_v5_on_val(cfg: dict, rel_path: str, accounts_path: str, labels: pd.DataFrame,
                      extra: list[str] = V5_EXTRA, log=print) -> dict:
    """Entrena v4 y v5 (= v4 + señales nuevas) con los mismos datos y los compara SOLO en
    validación. No mira la prueba: si v5 no supera el margen, no hace falta un examen nuevo."""
    from . import ibm_unpatterned as U

    t0 = time.time()
    p = cfg["ibm_aml"]
    budget, seed = p["alert_budget_accounts"], cfg["seed"]
    v4_feats = M.OWN_FEATURES + M.NETWORK_FEATURES
    v5_feats = v4_feats + extra
    con = D.connect(cfg)
    bounds = D.split_bounds(con, rel_path)
    wins = training_windows(bounds, cfg)

    def feats(ws, we):
        f = D.account_features(con, rel_path, ws, we, cfg)
        return f.join(U.extra_features(con, rel_path, accounts_path, ws, we)[extra], how="left")

    log(f"Ventanas de entrenamiento: {len(wins)} · señales nuevas: {', '.join(extra)}")
    parts = []
    for i, (ws, we) in enumerate(wins, 1):
        r = to_ranks(feats(ws, we), v5_feats)
        neg = r[r["label"] == 0].sample(frac=p["scale"]["negative_sample"], random_state=seed + i)
        parts.append(pd.concat([r[r["label"] == 1], neg]))
        log(f"  ventana {i}/{len(wins)} lista")
    train = pd.concat(parts, ignore_index=True)
    val_raw = feats(bounds["val"][0], bounds["val"][1] + pd.Timedelta(seconds=1))
    val = to_ranks(val_raw, v5_feats)
    y = val_raw["label"]

    pat = labels.set_index("application_id")["pattern"].reindex(val_raw.index).fillna("normal")
    unpatterned = (y == 1) & pat.isin(["laundering_other", "normal"])
    patterned = (y == 1) & ~unpatterned

    out = {}
    for name, fs in [("v4", v4_feats), ("v5", v5_feats)]:
        mdl = M.train_lgbm(train, val, fs, seed)
        s = pd.Series(mdl.predict_proba(val[fs])[:, 1], index=val_raw.index)
        top = s.nlargest(budget).index
        r = M.precision_at_budget(s, y, budget)
        out[name] = {"precision_val": r["precision"], "ic95": r["ic95_precision"],
                     "iteraciones": int(mdl.best_iteration_ or 0),
                     "recall_sin_patron": round(float(unpatterned[top].sum() / max(1, unpatterned.sum())), 4),
                     "recall_con_patron": round(float(patterned[top].sum() / max(1, patterned.sum())), 4)}
    margin = V3.min_gain(out["v4"]["precision_val"], budget)
    gain = out["v5"]["precision_val"] - out["v4"]["precision_val"]
    adopt = gain > margin and out["v5"]["iteraciones"] >= p["scale"]["min_best_iteration"]
    return {"señales_nuevas": extra, "ventanas": len(wins), "resultados_val": out,
            "mejora": round(gain, 4), "mejora_minima_exigida": round(margin, 4),
            "adoptar_v5": bool(adopt), "segundos": round(time.time() - t0, 1)}
