"""Entrenamiento de TRAMA en Kaggle: ajuste en validación y examen final único.

Protocolo (v4 con más capacidad y validación en dos mitades):
  1. HI-Medium · VALIDACIÓN: se comparan configuraciones (más árboles, más cuentas normales).
     Una configuración más grande solo se adopta si supera a la base por más que el margen de
     error. La prueba de HI-Medium ya se usó: aquí no se mira.
  2. LI-Medium · EXAMEN FINAL: con la configuración ya elegida (congelada), se entrena con el
     entrenamiento de LI-Medium, se decide en su validación si el modelo supera a la regla y la
     prueba se mide UNA sola vez.

Validación en dos mitades (corrección de la versión del 26/12/2026): las cuentas de validación se
reparten al azar en dos mitades. La mitad "parada" solo decide cuándo dejar de agregar árboles;
la mitad "decisión" solo decide qué configuración gana y si el modelo supera a la regla. Antes,
una sola validación hacía ambas cosas y la nota del modelo salía inflada (12,8 % en validación
frente a 7,3 % en la prueba de LI-Medium). El presupuesto de alertas se reparte igual: la mitad
de decisión usa la mitad del presupuesto, para conservar la misma proporción de alertas.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import ibm_duck as D
from . import ibm_index as V3
from . import ibm_model as M
from .ibm_scale import _rule, to_ranks, training_windows

FEATURES = M.OWN_FEATURES + M.NETWORK_FEATURES
ONE_SEC = pd.Timedelta(seconds=1)

# Configuraciones candidatas. La primera es la base (v4 tal como se midió en HI-Medium).
CANDIDATES = {
    "v4 base (2 000 árboles · 10 % normales)": {"n_estimators": 2000, "neg": 0.10},
    "v4 grande (8 000 árboles · 10 % normales)": {"n_estimators": 8000, "neg": 0.10},
    "v4 grande + datos (8 000 árboles · 25 % normales)": {"n_estimators": 8000, "neg": 0.25},
}


# --------------------------------------------------------------------------- datos

def build_sets(cfg: dict, rel_path: str, max_neg: float, log=print) -> dict:
    """Variables en rango de todas las ventanas de entrenamiento + validación completa.

    Se guarda la muestra MÁS GRANDE de cuentas normales (`max_neg`) con un número al azar `_u`:
    las configuraciones con menos normales usan el subconjunto `_u < neg`. Así todas las
    configuraciones se comparan con exactamente las mismas cuentas."""
    seed = cfg["seed"]
    con = D.connect(cfg)
    bounds = D.split_bounds(con, rel_path)
    wins = training_windows(bounds, cfg)
    log(f"{len(wins)} ventanas de entrenamiento (una cada {cfg['ibm_aml']['scale']['step_hours']} h)")
    parts, t = [], time.time()
    for i, (ws, we) in enumerate(wins, 1):
        r = to_ranks(D.account_features(con, rel_path, ws, we, cfg), FEATURES)
        rng = np.random.default_rng(seed + i)
        r["_u"] = rng.random(len(r))
        r.loc[r["label"] == 1, "_u"] = -1.0          # el lavado entra siempre
        parts.append(r[r["_u"] < max_neg])
        log(f"  ventana {i}/{len(wins)} · {len(r):,} cuentas · {int(r['label'].sum()):,} con lavado "
            f"· {(time.time() - t) / 60:.1f} min")
    train = pd.concat(parts, ignore_index=True)
    val_raw = D.account_features(con, rel_path, bounds["val"][0], bounds["val"][1] + ONE_SEC, cfg)
    val = to_ranks(val_raw, FEATURES)          # rangos con TODA la ventana, como en la prueba
    val.index = val_raw.index
    half = np.random.default_rng(seed).random(len(val)) < 0.5
    stop_idx, dec_idx = val.index[half], val.index[~half]
    log(f"Entrenamiento: {len(train):,} filas · validación: {len(val):,} cuentas "
        f"({int(val['label'].sum()):,} con lavado) → mitad parada {len(stop_idx):,} · "
        f"mitad decisión {len(dec_idx):,}")
    return {"con": con, "bounds": bounds, "windows": len(wins), "train": train,
            "val_raw": val_raw, "val": val,
            "val_stop": val.loc[stop_idx], "val_dec": val.loc[dec_idx],
            "val_dec_raw": val_raw.loc[dec_idx]}


def dec_budget(cfg: dict) -> int:
    """Presupuesto para la mitad de decisión: la mitad del presupuesto total."""
    return max(1, cfg["ibm_aml"]["alert_budget_accounts"] // 2)


def subset(train: pd.DataFrame, neg: float) -> pd.DataFrame:
    return train[train["_u"] < neg]


def fit(sets: dict, params: dict, features: list[str], seed: int):
    # La parada temprana SOLO mira la mitad "parada" de la validación
    return M.train_lgbm(subset(sets["train"], params["neg"]), sets["val_stop"], features, seed,
                        n_estimators=params["n_estimators"])


def score(model, X: pd.DataFrame, features: list[str]) -> pd.Series:
    return pd.Series(model.predict_proba(X[features])[:, 1], index=X.index)


# --------------------------------------------------------------------------- paso 1: elegir configuración

def choose_config(cfg: dict, sets: dict, candidates: dict = CANDIDATES, log=print) -> dict:
    """Compara configuraciones SOLO en validación. La base es la primera; otra se adopta solo
    si la supera por más que el margen de error (y aprende al menos `min_best_iteration`)."""
    budget, seed = dec_budget(cfg), cfg["seed"]
    min_it = cfg["ibm_aml"]["scale"]["min_best_iteration"]
    y = sets["val_dec_raw"]["label"]
    rows, models = [], {}
    for name, params in candidates.items():
        t = time.time()
        mdl = fit(sets, params, FEATURES, seed)
        r = M.precision_at_budget(score(mdl, sets["val_dec"], FEATURES), y, budget)
        models[name] = mdl
        rows.append({"configuración": name, **params, "precision_val": r["precision"],
                     "ic95": r["ic95_precision"], "iteraciones": int(mdl.best_iteration_ or 0),
                     "minutos": round((time.time() - t) / 60, 1)})
        log(f"  {name}: {r['precision']:.1%} · {rows[-1]['iteraciones']} iteraciones · "
            f"{rows[-1]['minutos']} min")
    table = pd.DataFrame(rows).set_index("configuración")
    base_name = next(iter(candidates))
    base = table.loc[base_name, "precision_val"]
    margin = V3.min_gain(base, budget)
    table["mejora_vs_base"] = table["precision_val"] - base
    table["adoptable"] = (table["mejora_vs_base"] > margin) & (table["iteraciones"] >= min_it)
    table.loc[base_name, "adoptable"] = True
    chosen = table[table["adoptable"]]["precision_val"].idxmax()
    log(f"\nMejora mínima exigida: {margin:.1%} → configuración elegida: {chosen}")
    return {"tabla": table, "margen": margin, "elegida": chosen,
            "params": dict(candidates[chosen]), "modelos": models}


# --------------------------------------------------------------------------- paso 2: examen final

def final_exam(cfg: dict, size: str, sdir: Path, params: dict, out_dir: Path, log=print) -> dict:
    """Entrena con la configuración congelada, decide en validación y mide la prueba UNA vez."""
    t0 = time.time()
    p = cfg["ibm_aml"]
    budget, seed = p["alert_budget_accounts"], cfg["seed"]
    rel_path = (sdir / "relations.parquet").as_posix()
    sets = build_sets(cfg, rel_path, params["neg"], log)

    models = {"modelo (cuenta + red)": (fit(sets, params, FEATURES, seed), FEATURES),
              "modelo (solo cuenta)": (fit(sets, params, M.OWN_FEATURES, seed), M.OWN_FEATURES)}

    # ---- decisión en validación: ¿el modelo supera a la regla?
    vb = dec_budget(cfg)
    y_val = sets["val_dec_raw"]["label"]
    rule_val = M.precision_at_budget(_rule(sets["val_dec_raw"]), y_val, vb)["precision"]
    margin = V3.min_gain(rule_val, vb)
    decision = {"regla_val": rule_val, "margen": round(margin, 4), "modelos": {}}
    best, best_prec = None, rule_val
    for name, (mdl, feats) in models.items():
        prec = M.precision_at_budget(score(mdl, sets["val_dec"], feats), y_val, vb)["precision"]
        it = int(mdl.best_iteration_ or 0)
        ok = it >= p["scale"]["min_best_iteration"] and prec - rule_val > margin
        decision["modelos"][name] = {"precision_val": prec, "iteraciones": it, "supera": bool(ok)}
        if ok and prec > best_prec:
            best, best_prec = name, prec
    decision["oficial"] = best or "regla: más contrapartes nuevas"
    log(f"\n[validación · mitad de decisión, {vb:,} alertas] regla {rule_val:.1%} · "
        f"mejora mínima {margin:.1%}")
    for name, d in decision["modelos"].items():
        log(f"  {name:<24} {d['precision_val']:.1%} · {d['iteraciones']} iteraciones · "
            + ("SUPERA a la regla" if d["supera"] else "no supera a la regla"))
    log(f"  → método oficial (decidido ANTES de ver la prueba): {decision['oficial']}")

    # Referencia para la app: percentiles de cada variable en validación (sin tocar la prueba)
    ref = sets["val_raw"][FEATURES].quantile(np.linspace(0, 1, 1001)).astype("float64")
    con, bounds = sets["con"], sets["bounds"]
    del sets

    # ---- prueba: UNA sola vez
    log("\nCalculando la ventana de prueba (examen final)...")
    test_raw = D.account_features(con, rel_path, bounds["test"][0], bounds["test"][1] + ONE_SEC, cfg)
    test = to_ranks(test_raw, FEATURES)
    test.index = test_raw.index
    y = test_raw["label"]
    ach = con.execute(f"""SELECT acc, count(*) n FROM (
        SELECT application_id acc FROM read_parquet('{rel_path}') WHERE split='test' AND rel_type='ACH'
        UNION ALL SELECT related_application_id FROM read_parquet('{rel_path}')
          WHERE split='test' AND rel_type='ACH') GROUP BY acc""").df().set_index("acc")["n"]
    rng = np.random.default_rng(seed)
    scores = {name: score(mdl, test, feats) for name, (mdl, feats) in models.items()}
    scores |= {
        "regla: más contrapartes nuevas": _rule(test_raw),
        "regla: más contrapartes": test_raw["deg"].astype(float),
        "regla: más ACH (artefacto)": ach.reindex(test_raw.index).fillna(0).astype(float),
        "al azar": pd.Series(rng.random(len(test_raw)), index=test_raw.index),
    }
    results = {k: M.precision_at_budget(v, y, budget) for k, v in scores.items()}

    lab = pd.read_parquet(sdir / "labels.parquet", columns=["application_id", "pattern"])
    pattern = lab.set_index("application_id")["pattern"].reindex(test_raw.index).fillna("normal")
    pattern = pattern.where(~((y == 1) & (pattern == "normal")), "laundering_other")

    # ---- guardar
    out_dir.mkdir(parents=True, exist_ok=True)
    mdl_full, _ = models["modelo (cuenta + red)"]
    mdl_full.booster_.save_model(str(out_dir / "trama_model.txt"))
    mdl_own, _ = models["modelo (solo cuenta)"]
    mdl_own.booster_.save_model(str(out_dir / "trama_model_solo_cuenta.txt"))
    ref.to_parquet(out_dir / "rank_reference.parquet")
    sc = pd.DataFrame({"label": y.astype("int8"), "pattern": pattern,
                       "score_modelo": scores["modelo (cuenta + red)"].astype("float32"),
                       "score_solo_cuenta": scores["modelo (solo cuenta)"].astype("float32"),
                       "score_regla": scores["regla: más contrapartes nuevas"].astype("float32")})
    sc.to_parquet(out_dir / "test_scores.parquet")
    # Casos de ejemplo para la app: alertas principales, todo el lavado y una muestra normal
    keep = (scores["modelo (cuenta + red)"].nlargest(5000).index.union(y[y == 1].index)
            .union(test_raw.sample(min(20000, len(test_raw)), random_state=seed).index))
    test_raw.loc[keep, FEATURES + ["label"]].join(pattern.rename("pattern")) \
        .to_parquet(out_dir / "example_cases.parquet")

    meta = {"dataset_examen": size, "params": params, "features": FEATURES,
            "own_features": M.OWN_FEATURES, "binarias": sorted(set(FEATURES) & {
                "no_history", "sends_and_receives", "hub_past", "merchant_past"}),
            "presupuesto_alertas": budget, "decision_en_validacion": decision,
            "cuentas_prueba": int(len(test_raw)), "cuentas_con_lavado_prueba": int(y.sum()),
            "resultados": results, "minutos": round((time.time() - t0) / 60, 1)}
    (out_dir / "metrics.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str),
                                          encoding="utf-8")
    log(f"\nListo en {meta['minutos']} min. Archivos guardados en {out_dir}")
    return {"meta": meta, "models": models, "test_raw": test_raw, "test": test, "scores": scores,
            "pattern": pattern}


def results_table(meta: dict) -> pd.DataFrame:
    base = meta["cuentas_con_lavado_prueba"] / meta["cuentas_prueba"]
    rows = []
    for name, r in meta["resultados"].items():
        lo, hi = r["ic95_precision"]
        rows.append({"método": name, "precisión": r["precision"], "margen 95 %": f"{lo:.1%} – {hi:.1%}",
                     "recall": r["recall"], "aciertos": r["aciertos"],
                     "× azar": round(r["precision"] / max(base, 1e-9), 1),
                     "oficial": "←" if name == meta["decision_en_validacion"]["oficial"] else ""})
    return pd.DataFrame(rows).set_index("método")


def capacity_curve(scores: dict, y: pd.Series, budgets=(100, 250, 500, 1000, 2000, 4000, 8000, 16000)):
    rows = []
    for name, s in scores.items():
        order = s.sort_values(ascending=False).index
        hits = y.loc[order].cumsum().to_numpy()
        for b in budgets:
            if b <= len(hits):
                rows.append({"método": name, "alertas": b, "precisión": hits[b - 1] / b,
                             "recall": hits[b - 1] / max(1, y.sum())})
    return pd.DataFrame(rows)
