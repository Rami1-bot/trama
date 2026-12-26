"""TRAMA aplicado a IBM AML: cuentas y transferencias en lugar de solicitudes y datos compartidos.

Principios (los mismos de TRAMA):
  1. Limpiar ruido que no revela redes (autotransferencias).
  2. Evitar fugas de información: separar por tiempo y excluir lo que cae fuera del periodo.
  3. Un nodo gigante (banco, planilla) no debe pesar: rareza + marca de hub.
  4. Alertar por COMUNIDAD (red), no por cuenta suelta.
  5. Comparar siempre con reglas simples, con el MISMO presupuesto de alertas.
  6. No depender de artefactos del generador (el formato ACH): se reporta aparte.

Ninguna variable del índice usa la etiqueta 'is_laundering'. La etiqueta solo se usa para evaluar.
"""

from __future__ import annotations

import math

import igraph as ig
import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- Silver: limpieza

def clean_and_split(rel: pd.DataFrame, cfg: dict, size: str) -> tuple[pd.DataFrame, dict]:
    """Quita autotransferencias, marca lo que cae fuera del periodo y separa por tiempo.

    Devuelve (transferencias limpias con columna 'split', reporte de limpieza).
    split ∈ {train, val, test, out_of_period}
    """
    p = cfg["ibm_aml"]
    start, end = (pd.Timestamp(d) for d in p["primary_period"][size])
    end_excl = end + pd.Timedelta(days=1)

    n0 = len(rel)
    is_self = rel["application_id"] == rel["related_application_id"]
    self_laundering = int(rel.loc[is_self, "is_laundering"].sum())
    rel = rel[~is_self].copy()

    in_period = (rel["timestamp"] >= start) & (rel["timestamp"] < end_excl)
    rel["split"] = "out_of_period"
    ts = rel.loc[in_period, "timestamp"]
    q_train, q_val = ts.quantile(p["split"][0]), ts.quantile(p["split"][0] + p["split"][1])
    rel.loc[in_period & (rel["timestamp"] <= q_train), "split"] = "train"
    rel.loc[in_period & (rel["timestamp"] > q_train) & (rel["timestamp"] <= q_val), "split"] = "val"
    rel.loc[in_period & (rel["timestamp"] > q_val), "split"] = "test"

    oop = rel[rel["split"] == "out_of_period"]
    report = {
        "transferencias_originales": int(n0),
        "autotransferencias_quitadas": int(is_self.sum()),
        "autotransferencias_con_lavado": self_laundering,
        "fuera_de_periodo": int(len(oop)),
        "fuera_de_periodo_con_lavado_%": round(100 * oop["is_laundering"].mean(), 1) if len(oop) else None,
        "periodo_principal": [str(start.date()), str(end.date())],
        "cortes_de_tiempo": {"train_hasta": str(q_train), "val_hasta": str(q_val)},
        "por_split": {
            s: {"transferencias": int(len(g)), "con_lavado": int(g["is_laundering"].sum())}
            for s, g in rel.groupby("split")
        },
    }
    return rel, report


# --------------------------------------------------------------------------- Gold: grafo

def hub_accounts(past: pd.DataFrame, cfg: dict) -> tuple[set, int]:
    """Cuentas hub (planillas, bancos) según su comportamiento en el PASADO.

    Ojo: el umbral se compara con contrapartes del pasado, no de la ventana evaluada (que es más
    corta). Si se mezclan, una planilla nunca llega al umbral y parece un "abanico" de lavado.
    """
    p = cfg["ibm_aml"]
    deg = pd.concat([
        past.groupby("application_id")["related_application_id"].nunique(),
        past.groupby("related_application_id")["application_id"].nunique(),
    ]).groupby(level=0).sum()
    thr = max(p["hub_min_degree"], int(deg.quantile(p["hub_degree_quantile"])))
    return set(deg[deg > thr].index), thr


def aggregate_edges(window: pd.DataFrame) -> pd.DataFrame:
    """Una fila por par (origen, destino) con número de transferencias, monto y tiempos."""
    w = window.assign(is_ach=(window["rel_type"] == "ACH").astype(int))
    return (w.groupby(["application_id", "related_application_id"])
            .agg(n_tx=("timestamp", "size"), amount=("amount_paid", "sum"),
                 t_min=("timestamp", "min"), t_max=("timestamp", "max"), n_ach=("is_ach", "sum"))
            .reset_index().rename(columns={"application_id": "src", "related_application_id": "dst"}))


def account_degrees(edges: pd.DataFrame) -> pd.Series:
    return pd.concat([edges.groupby("src")["dst"].nunique(),
                      edges.groupby("dst")["src"].nunique()]).groupby(level=0).sum()


def legit_context(past: pd.DataFrame, cfg: dict) -> dict:
    """Explicaciones legítimas aprendidas SOLO del pasado (equivalente al filtro de legitimidad):
      - relaciones conocidas: pares de cuentas que ya se transferían antes
      - comercios: cuentas que recibían de muchísimas contrapartes distintas
    """
    a = past["application_id"].to_numpy()
    b = past["related_application_id"].to_numpy()
    known = set(zip(np.minimum(a, b), np.maximum(a, b)))
    return {"known_pairs": known, "merchants": merchant_accounts(past, cfg)}


def merchant_accounts(past: pd.DataFrame, cfg: dict) -> set:
    """Cuentas que en el pasado recibían de muchísimas contrapartes distintas."""
    p = cfg["ibm_aml"]
    in_deg = past.groupby("related_application_id")["application_id"].nunique()
    return set(in_deg[in_deg >= max(p["merchant_min_in_degree"],
                                    in_deg.quantile(p["merchant_quantile"]))].index)


def suspicious_edges(edges: pd.DataFrame, hubs: set, legit: dict) -> pd.DataFrame:
    """Marca cada arista: ¿tiene explicación legítima? Solo las que no la tienen forman casos."""
    e = edges.copy()
    a, b = e["src"].to_numpy(), e["dst"].to_numpy()
    pair = list(zip(np.minimum(a, b), np.maximum(a, b)))
    e["known_pair"] = [x in legit["known_pairs"] for x in pair]
    e["to_merchant"] = e["dst"].isin(legit["merchants"])
    e["hub"] = e["src"].isin(hubs) | e["dst"].isin(hubs)
    e["unexplained"] = ~(e["known_pair"] | e["to_merchant"] | e["hub"])
    return e


def _burst_count(times: np.ndarray, amounts: np.ndarray, others: np.ndarray,
                 window_h: float, tol: float) -> int:
    """Máximo de contrapartes distintas con montos parecidos dentro de una ventana de tiempo."""
    order = np.argsort(times)
    t, a, o = times[order], amounts[order], others[order]
    best = 1
    for i in range(len(t)):
        j_end = np.searchsorted(t, t[i] + window_h * 3600, side="right")
        sel = slice(i, j_end)
        similar = np.abs(a[sel] / a[i] - 1) <= tol
        best = max(best, len(set(o[sel][similar])))
    return best


def motif_features(win: pd.DataFrame, unexplained_pairs: set, cfg: dict) -> pd.DataFrame:
    """Motivos de movimiento coordinado, por cuenta, usando solo transferencias sin explicación.

    fan_out_burst  contrapartes nuevas a las que envía montos parecidos en pocas horas
    fan_in_burst   contrapartes nuevas de las que recibe montos parecidos en pocas horas
    flow_through   recibe y reenvía casi el mismo monto en menos de 48 h (cuenta puente)
    """
    p = cfg["ibm_aml"]
    a = win["application_id"].to_numpy()
    b = win["related_application_id"].to_numpy()
    pair = pd.Series(list(zip(np.minimum(a, b), np.maximum(a, b))), index=win.index)
    w = win[pair.isin(unexplained_pairs)]
    w = w.assign(t=w["timestamp"].astype("int64") / 1e9, amt=w["amount_paid"].clip(lower=0.01))
    tol, wh = p["motif_amount_tolerance"], p["motif_window_hours"]

    rows: dict[str, dict] = {}
    for acc, g in w.groupby("application_id"):
        if g["related_application_id"].nunique() >= 2:
            rows.setdefault(acc, {})["fan_out_burst"] = _burst_count(
                g["t"].to_numpy(), g["amt"].to_numpy(), g["related_application_id"].to_numpy(), wh, tol)
    for acc, g in w.groupby("related_application_id"):
        if g["application_id"].nunique() >= 2:
            rows.setdefault(acc, {})["fan_in_burst"] = _burst_count(
                g["t"].to_numpy(), g["amt"].to_numpy(), g["application_id"].to_numpy(), wh, tol)

    # Cuenta puente: entrada seguida de una salida parecida en ≤ 48 h
    inc = w[["related_application_id", "t", "amt"]].rename(
        columns={"related_application_id": "acc", "amt": "amt_in", "t": "t_in"})
    out = w[["application_id", "t", "amt"]].rename(
        columns={"application_id": "acc", "amt": "amt_out", "t": "t_out"})
    both = set(inc["acc"]) & set(out["acc"])
    inc, out = inc[inc["acc"].isin(both)], out[out["acc"].isin(both)]
    # Para cada entrada, la PRIMERA salida posterior de esa cuenta (eficiente en millones de filas)
    m = pd.merge_asof(inc.sort_values("t_in"), out.sort_values("t_out"), left_on="t_in",
                      right_on="t_out", by="acc", direction="forward", allow_exact_matches=False,
                      tolerance=float(p["burst_hours"] * 3600)).dropna(subset=["t_out"])
    ok = (m["amt_out"] / m["amt_in"]).between(p["pass_through_ratio"], 1.05)
    for acc in m.loc[ok, "acc"].unique():
        rows.setdefault(acc, {})["flow_through"] = 1

    f = pd.DataFrame.from_dict(rows, orient="index")
    for col in ("fan_out_burst", "fan_in_burst", "flow_through"):
        if col not in f:
            f[col] = 0
    return f.fillna(0).astype(int)


def seed_accounts(motifs: pd.DataFrame, cfg: dict) -> set:
    k = cfg["ibm_aml"]["motif_min_burst"]
    s = motifs[(motifs["fan_out_burst"] >= k) | (motifs["fan_in_burst"] >= k)
               | (motifs["flow_through"] == 1)]
    return set(s.index)


def detect_account_communities(edges: pd.DataFrame, hubs: set, n_accounts: int,
                               resolution: float, seed: int, seeds: set | None = None) -> pd.Series:
    """Leiden sobre las aristas SIN explicación legítima (no dirigido, peso por rareza)."""
    import leidenalg as la

    deg = account_degrees(edges)
    e = edges[edges["unexplained"]].copy() if "unexplained" in edges else \
        edges[~edges["src"].isin(hubs) & ~edges["dst"].isin(hubs)].copy()
    if seeds is not None:  # solo aristas que tocan una cuenta con movimiento coordinado
        e = e[e["src"].isin(seeds) | e["dst"].isin(seeds)]
    rarity = np.log(n_accounts / deg)
    e["weight"] = np.minimum(e["src"].map(rarity).values, e["dst"].map(rarity).values)
    g = ig.Graph.TupleList(e[["src", "dst", "weight"]].itertuples(index=False),
                           directed=False, weights=True)
    g.simplify(combine_edges={"weight": "sum"})
    part = la.find_partition(g, la.RBConfigurationVertexPartition, weights="weight",
                             resolution_parameter=resolution, seed=seed)
    return pd.Series(part.membership, index=g.vs["name"], name="community")


# --------------------------------------------------------------------------- Gold: variables

def community_features(edges: pd.DataFrame, comm: pd.Series, n_accounts: int,
                       cfg: dict, motifs: pd.DataFrame | None = None
                       ) -> tuple[pd.DataFrame, pd.Series]:
    """Variables por comunidad (sin usar etiquetas). Devuelve (variables, cuentas→comunidad)."""
    p = cfg["ibm_aml"]
    sizes = comm.value_counts()
    keep = sizes[sizes >= p["min_community_size"]].index
    comm = comm[comm.isin(keep)]

    e = edges.assign(c_src=edges["src"].map(comm), c_dst=edges["dst"].map(comm))
    internal = e[e["c_src"].notna() & (e["c_src"] == e["c_dst"])].copy()
    if "unexplained" in internal:
        internal = internal[internal["unexplained"]]
    internal["community"] = internal["c_src"].astype(int)

    # Rareza de cada arista interna
    deg = account_degrees(edges)
    rarity = np.log(n_accounts / deg)
    internal["rarity"] = np.minimum(internal["src"].map(rarity).values,
                                    internal["dst"].map(rarity).values)

    # Abanicos dentro de la comunidad
    fan_out = internal.groupby(["community", "src"]).size().groupby(level=0).max()
    fan_in = internal.groupby(["community", "dst"]).size().groupby(level=0).max()
    outs = internal.groupby(["community", "src"]).size().rename("o")
    ins = internal.groupby(["community", "dst"]).size().rename("i")
    io = pd.concat([outs.rename_axis(["community", "acc"]),
                    ins.rename_axis(["community", "acc"])], axis=1).fillna(0)
    gather_scatter = ((io["i"] >= 2) & (io["o"] >= 2)).groupby(level=0).any()

    # Ciclos: componentes fuertemente conectados de 3+ cuentas (dentro de una comunidad)
    gd = ig.Graph.TupleList(internal[["src", "dst"]].itertuples(index=False), directed=True)
    scc = pd.Series(gd.connected_components(mode="strong").membership, index=gd.vs["name"])
    scc_size = scc.map(scc.value_counts())
    has_cycle = (scc_size[scc_size >= 3].index.to_series().map(comm).dropna().astype(int)
                 .drop_duplicates())

    # Cuentas puente: lo que entra ≈ lo que sale (en toda la ventana)
    amt_in = edges.groupby("dst")["amount"].sum()
    amt_out = edges.groupby("src")["amount"].sum()
    both = pd.concat([amt_in.rename("in"), amt_out.rename("out")], axis=1).dropna()
    ratio = np.minimum(both["in"], both["out"]) / np.maximum(both["in"], both["out"])
    is_pass = (ratio >= p["pass_through_ratio"]).reindex(comm.index, fill_value=False)
    pass_share = is_pass.groupby(comm).mean()

    agg = internal.groupby("community").agg(
        n_internal_edges=("src", "size"), n_tx=("n_tx", "sum"), amount=("amount", "sum"),
        t_min=("t_min", "min"), t_max=("t_max", "max"), n_ach=("n_ach", "sum"),
        mean_rarity=("rarity", "mean"))
    f = pd.DataFrame({"n_accounts": sizes[keep]}).join(agg, how="inner")
    f["density"] = f["n_internal_edges"] / (f["n_accounts"] * (f["n_accounts"] - 1))
    f["max_fan"] = pd.concat([fan_out, fan_in], axis=1).max(axis=1).reindex(f.index).fillna(0)
    f["gather_scatter"] = gather_scatter.reindex(f.index).fillna(False).astype(int)
    f["has_cycle"] = f.index.isin(has_cycle.values).astype(int)
    f["pass_through_share"] = pass_share.reindex(f.index).fillna(0)
    f["span_hours"] = (f["t_max"] - f["t_min"]).dt.total_seconds() / 3600
    f["ach_share"] = f["n_ach"] / f["n_tx"]
    f["rarity_norm"] = (f["mean_rarity"] / math.log(n_accounts)).clip(0, 1)

    # Coherencia de montos: en el lavado, los montos dentro de la red se parecen entre sí
    internal["amt_per_tx"] = internal["amount"] / internal["n_tx"]
    cv = internal.groupby("community")["amt_per_tx"].agg(lambda x: x.std(ddof=0) / x.mean())
    f["amount_cv"] = cv.reindex(f.index).fillna(1.0)

    # Motivos de movimiento coordinado
    m = (motifs if motifs is not None else pd.DataFrame(
        columns=["fan_out_burst", "fan_in_burst", "flow_through"])).reindex(comm.index).fillna(0)
    burst = m[["fan_out_burst", "fan_in_burst"]].max(axis=1)
    f["max_burst"] = burst.groupby(comm).max().reindex(f.index).fillna(0)
    f["flow_share"] = m["flow_through"].groupby(comm).mean().reindex(f.index).fillna(0)
    both_ways = ((m["fan_in_burst"] >= 2) & (m["fan_out_burst"] >= 2)).groupby(comm).any()
    f["gather_scatter"] = (f["gather_scatter"].astype(bool)
                           | both_ways.reindex(f.index).fillna(False)).astype(int)
    return f.drop(columns=["t_min", "t_max"]).rename_axis("community").reset_index(), comm


WEIGHTS = {"s_fan": 20, "s_flow": 20, "s_cycle": 15, "s_gather_scatter": 10, "s_coherence": 15,
           "s_burst": 10, "s_rarity": 10}


def score_communities(f: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    p = cfg["ibm_aml"]
    f = f.copy()
    f["s_fan"] = ((f["max_burst"] - 1) / 5).clip(0, 1)
    f["s_flow"] = f["flow_share"]
    f["s_cycle"] = f["has_cycle"].astype(float)
    f["s_gather_scatter"] = f["gather_scatter"].astype(float)
    f["s_coherence"] = (1 - f["amount_cv"]).clip(0, 1)
    f["s_burst"] = (1 - f["span_hours"] / (4 * p["burst_hours"])).clip(0, 1)
    f["s_rarity"] = f["rarity_norm"]
    weights = dict(WEIGHTS)
    if p["use_payment_format"]:
        f["s_ach"] = f["ach_share"]
        weights["s_ach"] = 20
    f["risk_index"] = sum(f[k] * w for k, w in weights.items()) / sum(weights.values()) * 100
    f["risk_index"] = f["risk_index"].round(1)
    return f.sort_values("risk_index", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- evaluación

def trama_alerts(scored: pd.DataFrame, comm: pd.Series, edges: pd.DataFrame,
                 budget: int) -> list[str]:
    """Llena el presupuesto con las cuentas de las comunidades de mayor índice.
    Si una comunidad no cabe entera, entran primero sus cuentas más conectadas."""
    deg = account_degrees(edges)
    members = comm.groupby(comm).apply(lambda s: list(s.index))
    alerted: list[str] = []
    for c in scored["community"]:
        accs = sorted(members[c], key=lambda a: -deg.get(a, 0))
        alerted.extend(accs[: budget - len(alerted)])
        if len(alerted) >= budget:
            break
    return alerted


def baseline_alerts(edges: pd.DataFrame, budget: int) -> dict[str, list[str]]:
    """Reglas simples típicas de un banco, con el mismo presupuesto."""
    deg = account_degrees(edges)
    n_tx = pd.concat([edges.groupby("src")["n_tx"].sum(),
                      edges.groupby("dst")["n_tx"].sum()]).groupby(level=0).sum()
    n_ach = pd.concat([edges.groupby("src")["n_ach"].sum(),
                       edges.groupby("dst")["n_ach"].sum()]).groupby(level=0).sum()
    return {
        "regla_mas_contrapartes": deg.nlargest(budget).index.tolist(),
        "regla_mas_transferencias": n_tx.nlargest(budget).index.tolist(),
        # Solo para mostrar el artefacto del generador; NO es una regla recomendable.
        "regla_mas_ach (artefacto)": n_ach.nlargest(budget).index.tolist(),
    }


def account_truth(window: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Cuentas positivas = participan en una transferencia de lavado DENTRO de la ventana."""
    bad = window[window["is_laundering"] == 1]
    positives = set(bad["application_id"]) | set(bad["related_application_id"])
    active = pd.Index(pd.concat([window["application_id"], window["related_application_id"]])
                      .unique(), name="application_id")
    t = pd.DataFrame(index=active)
    t["positive"] = t.index.isin(positives)
    t = t.join(labels.set_index("application_id")["pattern"], how="left")
    t.loc[~t["positive"], "pattern"] = "normal"
    t.loc[t["positive"] & (t["pattern"] == "normal"), "pattern"] = "laundering_other"
    return t


def metrics_for(alerted: list[str], truth: pd.DataFrame) -> dict:
    a = truth.index.intersection(pd.Index(alerted))
    pos = truth[truth["positive"]]
    tp = int(truth.loc[a, "positive"].sum())
    by_pattern = {}
    for pattern, grp in pos.groupby("pattern"):
        by_pattern[pattern] = round(len(grp.index.intersection(a)) / len(grp), 3)
    return {
        "alertas": len(alerted),
        "aciertos": tp,
        "precision": round(tp / len(alerted), 4) if alerted else 0.0,
        "recall": round(tp / len(pos), 4) if len(pos) else 0.0,
        "recall_por_patron": dict(sorted(by_pattern.items(), key=lambda x: -x[1])),
    }
