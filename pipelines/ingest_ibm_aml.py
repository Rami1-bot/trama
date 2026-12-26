"""Fuente externa: IBM Transactions for Anti-Money Laundering (Kaggle).

Tres pasos (se pueden correr juntos o por separado):
  --download    Kaggle → Bronze   (copia exacta de los archivos, nunca se modifica)
  --to-silver   Bronze → Silver   (esquema común de TRAMA, cuentas seudonimizadas)
  --explore     Resumen para analizar (y lo guarda en Gold como JSON)
  --build       Silver → Gold: aplica TRAMA en la ventana de prueba y lo compara con reglas simples
  --diagnose    Mide qué señales separan lavado de normal (en la ventana de validación)
  --model       TRAMA v2: modelo por cuenta + red, entrenado sin fugas y medido una vez en prueba
  --v3          TRAMA v3: índice transparente; ajusta en --tune-on (val) y mide en --size (test)

Uso:
  python pipelines/ingest_ibm_aml.py --download --to-silver --explore
  python pipelines/ingest_ibm_aml.py --explore --size LI-Small
  python pipelines/ingest_ibm_aml.py --to-silver --build        # sin volver a descargar

Licencia de los datos: CDLA-Sharing-1.0. No se suben al repositorio (data/ está en .gitignore).
Instalar: pip install -e ".[external]"

Cómo se adapta al esquema de TRAMA:
  cuenta (banco + número)            → entidad (equivale a una "solicitud" en el grafo)
  transferencia origen → destino     → relations (rel_type = formato de pago)
  Is Laundering                      → labels: una cuenta es positiva si participa en lavado
  archivo *_Patterns.txt             → labels.pattern (FAN-OUT, CYCLE, SCATTER-GATHER, ...)
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from trama import ibm
from trama.config import load_config
from trama.ibm import clean_and_split
from trama.io import write_json, write_table
from trama.privacy import get_salt, pseudonymize_series

DATASET = "ealtman2019/ibm-transactions-for-anti-money-laundering-aml"
SIZES = ["HI-Small", "LI-Small", "HI-Medium", "LI-Medium", "HI-Large", "LI-Large"]


def _bronze_dir(cfg: dict) -> Path:
    path = Path(cfg["paths"]["bronze"]) / "ibm_aml"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _silver_dir(cfg: dict, size: str) -> Path:
    path = Path(cfg["paths"]["silver"]) / "ibm_aml" / size
    path.mkdir(parents=True, exist_ok=True)
    return path


# --------------------------------------------------------------------------- 1. Kaggle → Bronze

def _download_with_retries(name: str, retries: int = 8, wait_s: int = 15) -> Path:
    """kagglehub retoma descargas cortadas; aquí solo reintentamos si la conexión se cae."""
    import time

    import kagglehub

    for attempt in range(1, retries + 1):
        try:
            return Path(kagglehub.dataset_download(DATASET, path=name))
        except Exception as e:  # conexión cortada, tiempo de espera agotado, etc.
            if attempt == retries:
                raise
            print(f"  ! Se cortó la descarga ({type(e).__name__}). "
                  f"Reintento {attempt}/{retries - 1} en {wait_s} s (retoma donde quedó)...")
            time.sleep(wait_s)


def download(cfg: dict, size: str) -> Path:
    """Descarga solo los dos archivos del tamaño elegido y los copia a Bronze sin tocarlos.

    Si el archivo ya está en Bronze, no lo vuelve a descargar.
    Alternativa manual: bájalos desde la web de Kaggle y cópialos en data/bronze/ibm_aml/.
    """
    out = _bronze_dir(cfg)
    for name in (f"{size}_Trans.csv", f"{size}_Patterns.txt"):
        target = out / name
        if target.exists() and target.stat().st_size > 0:
            print(f"[bronze] {name} ya existe, se omite la descarga")
            continue
        local = _download_with_retries(name)
        shutil.copy2(local, target)
        print(f"[bronze] {name}  ({target.stat().st_size / 1e6:.0f} MB)")
    return out


# --------------------------------------------------------------------------- 2. Bronze → Silver

def read_transactions(cfg: dict, size: str) -> pd.DataFrame:
    # Todo como texto: si no, pandas lee el banco "011" como el número 11 y deja de coincidir
    # con el archivo de patrones. Los montos se convierten a número después.
    tx = pd.read_csv(_bronze_dir(cfg) / f"{size}_Trans.csv", dtype=str)
    for col in ("Amount Received", "Amount Paid"):
        tx[col] = pd.to_numeric(tx[col])
    tx["Is Laundering"] = tx["Is Laundering"].astype(int)
    # El CSV trae dos columnas llamadas "Account"; pandas renombra la segunda a "Account.1".
    tx = tx.rename(columns={
        "Timestamp": "timestamp", "From Bank": "from_bank", "Account": "from_account",
        "To Bank": "to_bank", "Account.1": "to_account", "Amount Received": "amount_received",
        "Receiving Currency": "receiving_currency", "Amount Paid": "amount_paid",
        "Payment Currency": "payment_currency", "Payment Format": "payment_format",
        "Is Laundering": "is_laundering",
    })
    tx["timestamp"] = pd.to_datetime(tx["timestamp"])
    return tx


def read_patterns(cfg: dict, size: str) -> pd.DataFrame:
    """Lee el archivo de patrones: bloques 'BEGIN LAUNDERING ATTEMPT - <TIPO>: ...' con
    transacciones dentro, hasta 'END LAUNDERING ATTEMPT'. Devuelve una fila por cuenta y patrón."""
    rows, pattern, attempt = [], None, 0
    with open(_bronze_dir(cfg) / f"{size}_Patterns.txt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.startswith("BEGIN LAUNDERING ATTEMPT"):
                attempt += 1
                pattern = line.split(" - ", 1)[1].split(":")[0].strip()
            elif line.startswith("END LAUNDERING ATTEMPT"):
                pattern = None
            elif pattern and line:
                p = line.split(",")
                if len(p) >= 5:
                    rows.append({"attempt": attempt, "pattern": pattern,
                                 "from_key": f"{p[1]}|{p[2]}", "to_key": f"{p[3]}|{p[4]}"})
    return pd.DataFrame(rows, columns=["attempt", "pattern", "from_key", "to_key"])


def to_silver(cfg: dict, size: str) -> dict[str, pd.DataFrame]:
    salt = get_salt(cfg)
    tx = read_transactions(cfg, size)
    pats = read_patterns(cfg, size)

    tx["from_key"] = tx["from_bank"].astype(str) + "|" + tx["from_account"].astype(str)
    tx["to_key"] = tx["to_bank"].astype(str) + "|" + tx["to_account"].astype(str)
    tx["src"] = pseudonymize_series(tx["from_key"], salt, "acc_")
    tx["dst"] = pseudonymize_series(tx["to_key"], salt, "acc_")

    relations = tx[["src", "dst", "payment_format", "timestamp", "amount_paid",
                    "payment_currency", "amount_received", "receiving_currency",
                    "is_laundering"]].rename(columns={
        "src": "application_id", "dst": "related_application_id", "payment_format": "rel_type"})

    accounts = pd.concat([
        tx[["src", "from_bank"]].set_axis(["application_id", "bank"], axis=1),
        tx[["dst", "to_bank"]].set_axis(["application_id", "bank"], axis=1),
    ]).drop_duplicates("application_id")

    bad = tx[tx["is_laundering"] == 1]
    laundering_accounts = set(bad["src"]) | set(bad["dst"])
    labels = accounts[["application_id"]].copy()
    labels["is_fraud"] = labels["application_id"].isin(laundering_accounts).astype(int)
    labels["pattern"] = labels["is_fraud"].map({1: "laundering_other", 0: "normal"})
    labels["holdout"] = False

    if not pats.empty:
        key_to_id = dict(zip(tx["from_key"], tx["src"])) | dict(zip(tx["to_key"], tx["dst"]))
        acc_pat = pd.concat([pats[["from_key", "pattern"]].set_axis(["key", "pattern"], axis=1),
                             pats[["to_key", "pattern"]].set_axis(["key", "pattern"], axis=1)])
        acc_pat["application_id"] = acc_pat["key"].map(key_to_id)
        first_pattern = acc_pat.dropna().drop_duplicates("application_id").set_index(
            "application_id")["pattern"]
        mask = labels["application_id"].isin(first_pattern.index)
        labels.loc[mask, "pattern"] = labels.loc[mask, "application_id"].map(first_pattern)

    # Limpieza experta: sin autotransferencias, fuera de periodo marcado, separación por tiempo
    relations, report = clean_and_split(relations, cfg, size)

    out = _silver_dir(cfg, size)
    relations.to_parquet(out / "relations.parquet", index=False)
    accounts.to_parquet(out / "accounts.parquet", index=False)
    labels.to_parquet(out / "labels.parquet", index=False)
    write_json(report, cfg, "silver", f"ibm_aml/{size}/cleaning_report")
    print(f"[silver] {size}: {len(accounts):,} cuentas · {len(relations):,} transferencias · "
          f"{labels['is_fraud'].sum():,} cuentas con lavado")
    print(f"         quitadas {report['autotransferencias_quitadas']:,} autotransferencias · "
          f"{report['fuera_de_periodo']:,} fuera de periodo "
          f"({report['fuera_de_periodo_con_lavado_%']} % lavado) apartadas")
    return {"relations": relations, "accounts": accounts, "labels": labels}


# --------------------------------------------------------------------------- 3. Explorar

def explore(cfg: dict, size: str) -> dict:
    """Números clave para entender el dataset antes de aplicar TRAMA."""
    sdir = _silver_dir(cfg, size)
    rel = pd.read_parquet(sdir / "relations.parquet")
    lab = pd.read_parquet(sdir / "labels.parquet")

    out_deg = rel.groupby("application_id").size()
    in_deg = rel.groupby("related_application_id").size()
    by_format = (rel.groupby("rel_type")["is_laundering"]
                 .agg(transferencias="size", con_lavado="sum"))
    by_format["tasa_lavado_%"] = (100 * by_format["con_lavado"] / by_format["transferencias"]).round(3)
    patterns = lab[lab["is_fraud"] == 1]["pattern"].value_counts()

    summary = {
        "dataset": size,
        "transferencias": int(len(rel)),
        "cuentas": int(len(lab)),
        "transferencias_con_lavado": int(rel["is_laundering"].sum()),
        "una_de_cada_N_transferencias_es_lavado": round(len(rel) / max(1, rel["is_laundering"].sum())),
        "cuentas_con_lavado": int(lab["is_fraud"].sum()),
        "periodo": [str(rel["timestamp"].min()), str(rel["timestamp"].max())],
        "transferencias_por_cuenta_mediana": float(out_deg.median()),
        "cuenta_que_mas_envia": int(out_deg.max()),
        "cuenta_que_mas_recibe": int(in_deg.max()),
        "autotransferencias_quitadas": _cleaning_report(cfg, size).get(
            "autotransferencias_quitadas", 0),
        "monedas": int(rel["payment_currency"].nunique()),
        "por_formato_de_pago": by_format.sort_values("tasa_lavado_%", ascending=False)
                               .reset_index().to_dict("records"),
        "cuentas_con_lavado_por_patron": patterns.to_dict(),
    }
    write_json(summary, cfg, "gold", f"ibm_aml/{size}_summary")

    print(f"\n=== IBM AML {size} ===")
    for k in ["transferencias", "cuentas", "transferencias_con_lavado",
              "una_de_cada_N_transferencias_es_lavado", "cuentas_con_lavado", "periodo",
              "transferencias_por_cuenta_mediana", "cuenta_que_mas_envia", "cuenta_que_mas_recibe",
              "autotransferencias_quitadas", "monedas"]:
        v = summary[k]
        print(f"  {k:<42} {v:,}" if isinstance(v, int) else f"  {k:<42} {v}")
    print("\n  Lavado por formato de pago:")
    print(by_format.sort_values("tasa_lavado_%", ascending=False).to_string().replace("\n", "\n    "))
    print("\n  Cuentas con lavado por patrón:")
    print("    " + patterns.to_string().replace("\n", "\n    "))
    rep = _cleaning_report(cfg, size)
    if rep:
        print("\n  Separación por tiempo (sin autotransferencias):")
        for split, v in rep["por_split"].items():
            print(f"    {split:<14} {v['transferencias']:>10,} transferencias · "
                  f"{v['con_lavado']:>6,} con lavado")
    return summary


def _cleaning_report(cfg: dict, size: str) -> dict:
    import json

    path = _silver_dir(cfg, size) / "cleaning_report.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


# --------------------------------------------------------------------------- 4. Silver → Gold (TRAMA)

def build(cfg: dict, size: str, window: str = "test") -> dict:
    """Aplica TRAMA a la ventana elegida y la compara con reglas simples (mismo presupuesto)."""
    import time

    t0 = time.time()
    p = cfg["ibm_aml"]
    sdir = _silver_dir(cfg, size)
    rel = pd.read_parquet(sdir / "relations.parquet")
    labels = pd.read_parquet(sdir / "labels.parquet")

    order = ["train", "val", "test"]
    past = rel[rel["split"].isin(order[: order.index(window)] or ["train"])]
    win = rel[rel["split"] == window]
    hubs, thr = ibm.hub_accounts(past, cfg)          # hubs según el pasado
    legit = ibm.legit_context(past, cfg)             # relaciones conocidas y comercios (pasado)

    edges = ibm.aggregate_edges(win)
    deg = ibm.account_degrees(edges)
    n_accounts = len(deg)
    edges = ibm.suspicious_edges(edges, hubs, legit)
    ue = edges[edges["unexplained"]]
    unexplained_pairs = set(zip(np.minimum(ue["src"], ue["dst"]), np.maximum(ue["src"], ue["dst"])))
    motifs = ibm.motif_features(win, unexplained_pairs, cfg)   # movimiento coordinado
    seeds = ibm.seed_accounts(motifs, cfg)

    comm = ibm.detect_account_communities(edges, hubs, n_accounts,
                                          cfg["pipeline"]["leiden_resolution"], cfg["seed"], seeds)
    feats, comm = ibm.community_features(edges, comm, n_accounts, cfg, motifs)
    scored = ibm.score_communities(feats, cfg)

    budget = p["alert_budget_accounts"]
    truth = ibm.account_truth(win, labels)
    results = {"TRAMA": ibm.metrics_for(ibm.trama_alerts(scored, comm, edges, budget), truth)}
    for name, alerted in ibm.baseline_alerts(edges, budget).items():
        results[name] = ibm.metrics_for(alerted, truth)

    pos = int(truth["positive"].sum())
    metrics = {
        "dataset": size, "ventana": window, "presupuesto_alertas": budget,
        "cuentas_activas": n_accounts, "cuentas_con_lavado": pos,
        "tasa_base_%": round(100 * pos / n_accounts, 3),
        "precision_al_azar": round(pos / n_accounts, 4),
        "umbral_hub": thr, "hubs": len(hubs), "comunidades": int(len(scored)),
        "comercios": len(legit["merchants"]),
        "cuentas_semilla": len(seeds),
        "aristas_sin_explicacion_%": round(100 * edges["unexplained"].mean(), 1),
        "usa_formato_de_pago": p["use_payment_format"],
        "resultados": results, "segundos": round(time.time() - t0, 1),
    }
    write_table(scored, cfg, "gold", f"ibm_aml/{size}_{window}_communities")
    write_json(metrics, cfg, "gold", f"ibm_aml/{size}_{window}_metrics")

    print(f"\n=== TRAMA sobre IBM AML {size} · ventana '{window}' ===")
    print(f"  {n_accounts:,} cuentas activas · {pos:,} con lavado ({metrics['tasa_base_%']} %) · "
          f"{len(hubs)} hubs (> {thr} contrapartes) · {len(scored):,} comunidades")
    print(f"  Filtro de legitimidad: {len(legit['merchants']):,} comercios · solo "
          f"{metrics['aristas_sin_explicacion_%']} % de las relaciones no tiene explicación · "
          f"{len(seeds):,} cuentas con movimiento coordinado")
    print(f"  Presupuesto: {budget:,} cuentas alertadas por cada método · "
          f"al azar acertarías {metrics['precision_al_azar']:.2%}\n")
    print(f"  {'Método':<30}{'Precisión':>10}{'Recall':>9}{'Aciertos':>10}")
    for name, r in results.items():
        print(f"  {name:<30}{r['precision']:>10.1%}{r['recall']:>9.1%}{r['aciertos']:>10,}")
    print("\n  Recall de TRAMA por patrón:")
    for pat, v in results["TRAMA"]["recall_por_patron"].items():
        print(f"    {pat:<20} {v:.1%}")
    print(f"\n  ({metrics['segundos']} s)")
    return metrics


def model(cfg: dict, size: str) -> dict:
    """TRAMA v2: modelo por cuenta con señales propias y de red. Una sola medición en prueba."""
    import time

    import igraph as ig

    from trama import ibm_model as M

    t0 = time.time()
    sdir = _silver_dir(cfg, size)
    rel = pd.read_parquet(sdir / "relations.parquet")
    labels = pd.read_parquet(sdir / "labels.parquet").set_index("application_id")["pattern"]
    budget = cfg["ibm_aml"]["alert_budget_accounts"]

    w = M.make_windows(rel, cfg)
    print(f"Ventanas: {len(w['train'])} de entrenamiento, 1 de validación, 1 de prueba "
          f"(duración {w['test'][0][1] - w['test'][0][0]})")
    train = M.build_dataset(rel, w["train"], cfg)
    val = M.build_dataset(rel, w["val"], cfg)
    test = M.build_dataset(rel, w["test"], cfg)
    print(f"Cuentas: entrenamiento {len(train):,} ({train['label'].sum():,} con lavado) · "
          f"validación {len(val):,} ({val['label'].sum():,}) · prueba {len(test):,} "
          f"({test['label'].sum():,})")

    full = M.OWN_FEATURES + M.NETWORK_FEATURES
    m_full = M.train_lgbm(train, val, full, cfg["seed"])
    m_own = M.train_lgbm(train, val, M.OWN_FEATURES, cfg["seed"])

    y = test["label"]
    s_full = pd.Series(m_full.predict_proba(test[full])[:, 1], index=test.index)
    s_own = pd.Series(m_own.predict_proba(test[M.OWN_FEATURES])[:, 1], index=test.index)
    win = rel[rel["split"] == "test"]
    ach = pd.concat([win.loc[win["rel_type"] == "ACH", "application_id"],
                     win.loc[win["rel_type"] == "ACH", "related_application_id"]]).value_counts()
    rng = np.random.default_rng(cfg["seed"])
    candidates = {
        "TRAMA v2 (cuenta + red)": s_full,
        "TRAMA v2 sin variables de red": s_own,
        "regla: más contrapartes nuevas": test["new_cp"] + test["deg"] * 1e-6,
        "regla: más contrapartes": test["deg"].astype(float),
        "regla: más transferencias": (test["n_tx_out"] + test["n_tx_in"]).astype(float),
        "regla: más ACH (artefacto)": ach.reindex(test.index).fillna(0).astype(float),
        "al azar": pd.Series(rng.random(len(test)), index=test.index),
    }
    results = {k: M.precision_at_budget(v, y, budget) for k, v in candidates.items()}

    # Recall de TRAMA v2 por patrón
    top = s_full.nlargest(budget).index
    pos = test[test["label"] == 1].copy()
    pos["pattern"] = labels.reindex(pos.index).fillna("laundering_other").replace(
        "normal", "laundering_other")
    by_pattern = pos.assign(hit=pos.index.isin(top)).groupby("pattern")["hit"].mean() \
        .sort_values(ascending=False).round(3)

    # Casos: cuentas alertadas conectadas entre sí en la ventana de prueba
    e = win[win["application_id"].isin(top) & win["related_application_id"].isin(top)]
    g = ig.Graph.TupleList(e[["application_id", "related_application_id"]].drop_duplicates()
                           .itertuples(index=False), directed=False)
    comp = pd.Series(g.connected_components().membership).value_counts()
    cases = {"cuentas_en_red": int(comp.sum()), "casos_de_2_o_mas": int((comp >= 2).sum()),
             "caso_mas_grande": int(comp.max()) if len(comp) else 0,
             "cuentas_aisladas": int(budget - comp.sum())}

    imp = M.shap_importance(m_full, test[full]).head(10)
    metrics = {
        "dataset": size, "presupuesto_alertas": budget,
        "cuentas_prueba": int(len(test)), "cuentas_con_lavado_prueba": int(y.sum()),
        "iteraciones": {"cuenta+red": int(m_full.best_iteration_ or 0),
                        "solo_cuenta": int(m_own.best_iteration_ or 0)},
        "resultados": results, "recall_por_patron": by_pattern.to_dict(),
        "casos": cases, "importancia_shap_top10": imp.round(4).to_dict(),
        "segundos": round(time.time() - t0, 1),
    }
    write_json(metrics, cfg, "gold", f"ibm_aml/{size}_model_metrics")
    write_table(test.assign(score=s_full).reset_index(), cfg, "gold", f"ibm_aml/{size}_test_scored")

    print(f"\n=== TRAMA v2 sobre IBM AML {size} · prueba (medida una sola vez) ===")
    print(f"  {len(test):,} cuentas · {y.sum():,} con lavado ({y.mean():.2%}) · "
          f"presupuesto {budget:,} alertas por método\n")
    print(f"  {'Método':<34}{'Precisión':>10}{'Recall':>9}{'Aciertos':>10}")
    for name, r in results.items():
        print(f"  {name:<34}{r['precision']:>10.1%}{r['recall']:>9.1%}{r['aciertos']:>10,}")
    print("\n  Recall de TRAMA v2 por patrón:")
    for pat, v in by_pattern.items():
        print(f"    {pat:<20} {v:.1%}")
    print(f"\n  Casos: {cases['casos_de_2_o_mas']:,} redes de 2+ cuentas (la mayor con "
          f"{cases['caso_mas_grande']}) · {cases['cuentas_aisladas']:,} cuentas aisladas")
    print("\n  Señales que más pesan (SHAP):")
    for k, v in imp.items():
        print(f"    {k:<24} {v:.4f}")
    print(f"\n  ({metrics['segundos']} s)")
    return metrics


def index_v3(cfg: dict, tune_size: str, eval_size: str) -> dict:
    """TRAMA v3: ajusta pesos en la validación de `tune_size` y mide UNA vez en la prueba de
    `eval_size` (un dataset que no se usó para ajustar nada)."""
    import time

    import igraph as ig

    from trama import ibm_index as V3
    from trama import ibm_model as M

    t0 = time.time()
    budget = cfg["ibm_aml"]["alert_budget_accounts"]

    # ---- 1. Ajuste: solo validación de tune_size
    rel_t = pd.read_parquet(_silver_dir(cfg, tune_size) / "relations.parquet")
    (vs, ve), = M.make_windows(rel_t, cfg)["val"]
    val = M.account_features(rel_t, vs, ve, cfg)
    best, grid = V3.tune(val, budget)
    del rel_t
    print(f"\n[ajuste] {tune_size} · validación · {len(val):,} cuentas ({val['label'].sum():,} con lavado)")
    print(f"  Regla sola en validación: {best['precision_val_regla']:.1%} · mejor combinación "
          f"(w_red={best['mejor_w_red']}, w_monto={best['mejor_w_monto']}): "
          f"{best['mejor_precision_val']:.1%}")
    print(f"  Mejora: {best['mejora']:+.1%} · mínima exigida (margen de error): "
          f"{best['mejora_minima_exigida']:.1%} → "
          + ("SE ADOPTA la combinación" if best["adoptada"] else
             "NO se adopta: es ruido, TRAMA v3 = regla de contrapartes nuevas"))

    # ---- 2. Medición final: prueba de eval_size, una sola vez
    rel_e = pd.read_parquet(_silver_dir(cfg, eval_size) / "relations.parquet")
    labels = pd.read_parquet(_silver_dir(cfg, eval_size) / "labels.parquet") \
        .set_index("application_id")["pattern"]
    (ts, te), = M.make_windows(rel_e, cfg)["test"]
    test = M.account_features(rel_e, ts, te, cfg)
    y = test["label"]
    win = rel_e[rel_e["split"] == "test"]
    ach = pd.concat([win.loc[win["rel_type"] == "ACH", "application_id"],
                     win.loc[win["rel_type"] == "ACH", "related_application_id"]]).value_counts()
    rng = np.random.default_rng(cfg["seed"])
    s_v3 = V3.score(test, best["w_red"], best["w_monto"])
    candidates = {"TRAMA v3": s_v3} if best["adoptada"] else {}
    candidates |= {
        "regla: más contrapartes nuevas" + ("" if best["adoptada"] else " (= TRAMA v3)"):
            V3.score(test, 0, 0),
        "regla: más contrapartes": test["deg"].astype(float),
        "regla: más transferencias": (test["n_tx_out"] + test["n_tx_in"]).astype(float),
        "regla: más ACH (artefacto)": ach.reindex(test.index).fillna(0).astype(float),
        "al azar": pd.Series(rng.random(len(test)), index=test.index),
    }
    results = {k: M.precision_at_budget(v, y, budget) for k, v in candidates.items()}

    top = s_v3.nlargest(budget).index
    pos = test[y == 1].copy()
    pos["pattern"] = labels.reindex(pos.index).fillna("laundering_other").replace(
        "normal", "laundering_other")
    by_pattern = pos.assign(hit=pos.index.isin(top)).groupby("pattern")["hit"].mean() \
        .sort_values(ascending=False).round(3)

    e = win[win["application_id"].isin(top) & win["related_application_id"].isin(top)]
    pairs = e[["application_id", "related_application_id"]].drop_duplicates()
    comp = pd.Series(ig.Graph.TupleList(pairs.itertuples(index=False), directed=False)
                     .connected_components().membership).value_counts() if len(pairs) else pd.Series(dtype=int)
    cases = {"casos_de_2_o_mas": int((comp >= 2).sum()),
             "caso_mas_grande": int(comp.max()) if len(comp) else 0,
             "cuentas_en_casos": int(comp.sum()) if len(comp) else 0}

    metrics = {
        "ajustado_en": f"{tune_size} · validación", "medido_en": f"{eval_size} · prueba",
        "pesos": best, "busqueda": grid.to_dict("records"), "presupuesto_alertas": budget,
        "cuentas_prueba": int(len(test)), "cuentas_con_lavado_prueba": int(y.sum()),
        "resultados": results, "recall_por_patron": by_pattern.to_dict(), "casos": cases,
        "segundos": round(time.time() - t0, 1),
    }
    write_json(metrics, cfg, "gold", f"ibm_aml/v3_{tune_size}_to_{eval_size}")
    write_table(test.assign(score=s_v3).reset_index(), cfg, "gold", f"ibm_aml/{eval_size}_v3_scored")

    print(f"\n=== TRAMA v3 · medido UNA vez en {eval_size} · prueba ===")
    print(f"  {len(test):,} cuentas · {y.sum():,} con lavado ({y.mean():.2%}) · "
          f"presupuesto {budget:,} alertas por método\n")
    print(f"  {'Método':<44}{'Precisión':>10}{'margen 95 %':>16}{'Recall':>9}{'Aciertos':>10}"
          f"{'× azar':>8}")
    rnd = max(results["al azar"]["precision"], y.mean())
    for name, r in results.items():
        lo, hi = r["ic95_precision"]
        print(f"  {name:<44}{r['precision']:>10.1%}{f'{lo:.1%} – {hi:.1%}':>16}"
              f"{r['recall']:>9.1%}{r['aciertos']:>10,}{r['precision'] / rnd:>8.1f}")
    print("\n  Recall de TRAMA v3 por patrón:")
    for pat, v in by_pattern.items():
        print(f"    {pat:<20} {v:.1%}")
    print(f"\n  Casos: {cases['casos_de_2_o_mas']:,} redes de 2+ cuentas alertadas "
          f"(la mayor con {cases['caso_mas_grande']})")
    print(f"\n  ({metrics['segundos']} s)")
    return metrics


def diagnose(cfg: dict, size: str, window: str = "val") -> dict:
    from trama.ibm_diagnose import diagnose as run_diagnosis
    from trama.ibm_diagnose import print_report

    sdir = _silver_dir(cfg, size)
    rel = pd.read_parquet(sdir / "relations.parquet")
    labels = pd.read_parquet(sdir / "labels.parquet")
    print(f"Diagnosticando {size} en la ventana '{window}' (puede tardar unos minutos)...")
    d = run_diagnosis(rel, labels, cfg, window)
    print_report(d)
    write_json(d, cfg, "gold", f"ibm_aml/{size}_{window}_diagnosis")
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--size", default="HI-Small", choices=SIZES)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--to-silver", action="store_true")
    ap.add_argument("--explore", action="store_true")
    ap.add_argument("--build", action="store_true", help="aplicar TRAMA (Silver → Gold)")
    ap.add_argument("--v3", action="store_true",
                    help="TRAMA v3: ajusta en la validación de --tune-on y mide una vez en --size")
    ap.add_argument("--tune-on", default="HI-Small", choices=SIZES)
    ap.add_argument("--model", action="store_true",
                    help="TRAMA v2: modelo por cuenta + red, entrenado sin fugas")
    ap.add_argument("--diagnose", action="store_true",
                    help="medir qué señales separan lavado de normal (ventana val por defecto)")
    ap.add_argument("--window", default=None, choices=["train", "val", "test"],
                    help="ventana a usar (por defecto: test para --build, val para --diagnose)")
    args = ap.parse_args()
    if not (args.download or args.to_silver or args.explore or args.build or args.diagnose
            or args.model or args.v3):
        ap.error("indica al menos un paso: --download, --to-silver, --explore, --diagnose, "
                 "--build, --model o --v3")
    config = load_config()
    if args.download:
        download(config, args.size)
    if args.to_silver:
        to_silver(config, args.size)
    if args.explore:
        explore(config, args.size)
    if args.diagnose:
        diagnose(config, args.size, args.window or "val")
    if args.build:
        build(config, args.size, args.window or "test")
    if args.model:
        model(config, args.size)
    if args.v3:
        index_v3(config, args.tune_on, args.size)
