"""Paquete de red para la app: redes alrededor de casos, comunidades entre alertas y ritmo temporal.

Trabaja sobre la ventana de PRUEBA de LI-Medium, que ya se midió una vez en el notebook 02.
Aquí no se toma ninguna decisión de modelado: solo se exportan datos para mostrar y explicar.

Archivos que produce (`out_dir`):
  nodes.parquet          cuentas que aparecen en alguna red (puntajes, prioridad, banco, grado)
  edges.parquet          relaciones agregadas en la ventana (transferencias, monto, fechas, si es nueva)
  egos.parquet           casos de ejemplo y su grupo (alerta principal, lavado no detectado, normal)
  communities.parquet    comunidades de Leiden entre las alertas, con sus estadísticas
  community_members.parquet · community_edges.parquet · heatmap.parquet (comunidad × 12 h)
  summary.json           prioridades, histograma de puntajes y alertas por ventana de 12 h
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import ibm_duck as D

# Niveles de prioridad según el puesto en el ranking (salen de la curva de capacidad)
PRIORITY_CUTS = [("critica", 100), ("alta", 2000), ("media", 8000)]
BUCKET_HOURS = 12


def priority_band(rank: pd.Series) -> pd.Series:
    out = pd.Series("baja", index=rank.index, dtype=object)
    for name, cut in reversed(PRIORITY_CUTS):
        out[rank <= cut] = name
    return out


def _sql_list(con, name: str, values) -> None:
    con.register(name, pd.DataFrame({"acc": pd.Index(values).unique()}))


def build_graph_pack(cfg: dict, sdir: Path, model_dir: Path, out_dir: Path, *, n_top: int = 300,
                     n_missed: int = 150, n_normal: int = 150, max_neighbors: int = 40,
                     hub_degree: int = 200, alert_budget: int = 2000, log=print) -> dict:
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    rel = (sdir / "relations.parquet").as_posix()
    con = D.connect(cfg)
    try:
        con.execute("SET enable_progress_bar = false")
    except Exception:  # en Jupyter sin ipywidgets DuckDB no deja cambiarlo; no es importante
        pass
    b = D.split_bounds(con, rel)
    t0, t1 = b["test"][0], b["test"][1] + pd.Timedelta(seconds=1)

    sc = pd.read_parquet(model_dir / "test_scores.parquet")
    sc["rank"] = sc["score_modelo"].rank(ascending=False, method="first").astype(int)
    sc["prioridad"] = priority_band(sc["rank"])

    # ---------------------------------------------------------------- casos de ejemplo
    rng = np.random.default_rng(cfg["seed"])
    top = sc.nsmallest(n_top, "rank").index
    missed_pool = sc[(sc["label"] == 1) & (sc["rank"] > alert_budget)].index
    normal_pool = sc[(sc["label"] == 0) & (sc["rank"] > alert_budget)].index
    pick = lambda pool, k: pd.Index(rng.choice(pool, size=min(k, len(pool)), replace=False))  # noqa: E731
    egos = pd.concat([
        pd.DataFrame({"acc": top, "grupo": "alerta_principal"}),
        pd.DataFrame({"acc": pick(missed_pool, n_missed), "grupo": "lavado_no_detectado"}),
        pd.DataFrame({"acc": pick(normal_pool, n_normal), "grupo": "normal"}),
    ], ignore_index=True).drop_duplicates("acc")
    log(f"Casos de ejemplo: {egos['grupo'].value_counts().to_dict()}")

    con.execute(f"""CREATE OR REPLACE TEMP VIEW t AS
        SELECT application_id src, related_application_id dst, timestamp ts, amount_paid amt,
               is_laundering lav FROM read_parquet('{rel}') WHERE split = 'test'""")
    deg_all = con.execute("""SELECT acc, count(DISTINCT cp) deg FROM (
            SELECT src acc, dst cp FROM t UNION ALL SELECT dst, src FROM t) GROUP BY acc""") \
        .df().set_index("acc")["deg"]

    # ---------------------------------------------------------------- redes alrededor de cada caso
    _sql_list(con, "seeds", egos["acc"])
    agg = """count(*) n_tx, sum(amt) total, min(ts) first_ts, max(ts) last_ts, max(lav) lav"""
    e1 = con.execute(f"""SELECT src, dst, {agg} FROM t
        WHERE src IN (SELECT acc FROM seeds) OR dst IN (SELECT acc FROM seeds) GROUP BY 1, 2""").df()
    seeds = set(egos["acc"])
    long = pd.concat([
        e1[e1["src"].isin(seeds)].rename(columns={"src": "seed", "dst": "nb"}),
        e1[e1["dst"].isin(seeds)].rename(columns={"dst": "seed", "src": "nb"}),
    ])
    long = long.groupby(["seed", "nb"], as_index=False)["total"].sum()
    kept = long.sort_values("total", ascending=False).groupby("seed").head(max_neighbors)
    shown = kept.groupby("seed").size()
    egos["vecinos_total"] = egos["acc"].map(deg_all).fillna(0).astype(int)
    egos["vecinos_mostrados"] = egos["acc"].map(shown).fillna(0).astype(int)
    nodes_set = seeds | set(kept["nb"])

    # Relaciones entre todos los nodos mostrados (incluye las que hay entre vecinos: triángulos)
    _sql_list(con, "shown", list(nodes_set))
    edges = con.execute(f"""SELECT src, dst, {agg} FROM t
        WHERE src IN (SELECT acc FROM shown) AND dst IN (SELECT acc FROM shown) GROUP BY 1, 2""").df()
    pairs = set(zip(kept["seed"], kept["nb"])) | set(zip(kept["nb"], kept["seed"]))
    is_ego_edge = [(s, d) in pairs for s, d in zip(edges["src"], edges["dst"])]
    nb_of_seed = set(kept["nb"]) | seeds
    edges = edges[np.array(is_ego_edge) | (edges["src"].isin(nb_of_seed) & edges["dst"].isin(nb_of_seed))]

    # ¿La relación es NUEVA? = esa pareja nunca se había relacionado antes de la ventana de prueba
    con.register("pairs_df", edges[["src", "dst"]])
    old = con.execute(f"""SELECT DISTINCT p.src, p.dst FROM pairs_df p JOIN read_parquet('{rel}') r
        ON ((r.application_id = p.src AND r.related_application_id = p.dst)
         OR (r.application_id = p.dst AND r.related_application_id = p.src))
        WHERE r.timestamp < TIMESTAMP '{t0}'""").df()
    old_set = set(zip(old["src"], old["dst"]))
    edges["nueva"] = [(s, d) not in old_set for s, d in zip(edges["src"], edges["dst"])]
    edges = edges.reset_index(drop=True)

    banks = pd.read_parquet(sdir / "accounts.parquet").set_index("application_id")["bank"]
    nodes = pd.DataFrame(index=pd.Index(sorted(set(edges["src"]) | set(edges["dst"]) | seeds), name="acc"))
    nodes = nodes.join(sc[["score_modelo", "score_regla", "rank", "prioridad", "label", "pattern"]])
    nodes["banco"] = banks.reindex(nodes.index).to_numpy()
    nodes["grado"] = deg_all.reindex(nodes.index).fillna(0).astype(int)
    nodes["hub"] = nodes["grado"] > hub_degree
    log(f"Redes: {len(nodes):,} cuentas y {len(edges):,} relaciones "
        f"({edges['nueva'].mean():.0%} nuevas)")

    # ---------------------------------------------------------------- comunidades entre alertas
    alerts = sc.nsmallest(alert_budget, "rank").index
    _sql_list(con, "alerts", alerts)
    ce = con.execute(f"""SELECT least(src, dst) a, greatest(src, dst) b, {agg} FROM t
        WHERE src IN (SELECT acc FROM alerts) OR dst IN (SELECT acc FROM alerts) GROUP BY 1, 2""").df()
    hubs = set(deg_all[deg_all > hub_degree].index)
    ce = ce[~ce["a"].isin(hubs) & ~ce["b"].isin(hubs)]
    # Una red es lo que UNE alertas: se quedan las alertas y las cuentas puente que tocan a 2 o más
    # alertas. Las hojas (tocan a una sola alerta) no aportan estructura y solo inflan el dibujo.
    al = set(alerts)
    touch = pd.concat([ce.loc[ce["a"].isin(al), ["b", "a"]].set_axis(["x", "alert"], axis=1),
                       ce.loc[ce["b"].isin(al), ["a", "b"]].set_axis(["x", "alert"], axis=1)])
    bridges = set(touch.groupby("x")["alert"].nunique().loc[lambda s: s >= 2].index) - al
    keep_nodes = al | bridges
    ce = ce[ce["a"].isin(keep_nodes) & ce["b"].isin(keep_nodes)]
    members, comm_stats, comm_edges, heat = _communities(ce, set(alerts), sc, log)

    # ---------------------------------------------------------------- resumen para el panel
    pr = sc.groupby("prioridad")["label"].agg(["size", "sum"]).reindex(["critica", "alta", "media", "baja"]).fillna(0)
    prio = [{"prioridad": k, "cuentas": int(r["size"]), "con_lavado": int(r["sum"]),
             "tasa": float(r["sum"] / max(r["size"], 1))} for k, r in pr.iterrows()]
    bins = np.linspace(-4, 0, 41)
    ls = np.log10(sc["score_modelo"].clip(1e-4, 1))
    hist = {"bordes_log10": bins.round(2).tolist(),
            "normal": np.histogram(ls[sc["label"] == 0], bins)[0].tolist(),
            "lavado": np.histogram(ls[sc["label"] == 1], bins)[0].tolist()}
    tl = con.execute(f"""SELECT time_bucket(INTERVAL {BUCKET_HOURS} HOUR, ts) ventana, count(*) n_tx,
        sum(CASE WHEN src IN (SELECT acc FROM alerts) OR dst IN (SELECT acc FROM alerts) THEN 1 ELSE 0 END) n_tx_alertas,
        sum(lav) n_tx_lavado FROM t GROUP BY 1 ORDER BY 1""").df()
    tl["ventana"] = tl["ventana"].astype(str)
    summary = {
        "dataset": "LI-Medium (ventana de prueba)", "desde": str(t0), "hasta": str(b["test"][1]),
        "cuentas": int(len(sc)), "cuentas_con_lavado": int(sc["label"].sum()),
        "presupuesto_alertas": alert_budget, "cortes_prioridad": dict(PRIORITY_CUTS),
        "prioridades": prio, "histograma_puntajes": hist,
        "alertas_por_ventana": tl.to_dict(orient="records"),
        "comunidades": int(len(comm_stats)), "redes_ejemplo": int(len(egos)),
    }

    # ---------------------------------------------------------------- guardar
    nodes.reset_index().to_parquet(out_dir / "nodes.parquet", index=False)
    edges.to_parquet(out_dir / "edges.parquet", index=False)
    egos.to_parquet(out_dir / "egos.parquet", index=False)
    comm_stats.to_parquet(out_dir / "communities.parquet", index=False)
    members.to_parquet(out_dir / "community_members.parquet", index=False)
    comm_edges.to_parquet(out_dir / "community_edges.parquet", index=False)
    heat.to_parquet(out_dir / "heatmap.parquet", index=False)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str),
                                          encoding="utf-8")
    size_mb = sum(p.stat().st_size for p in out_dir.iterdir()) / 1e6
    log(f"Listo en {(time.time() - t_start) / 60:.1f} min · {size_mb:.1f} MB en {out_dir}")
    return {"nodes": nodes, "edges": edges, "egos": egos, "communities": comm_stats,
            "members": members, "heatmap": heat, "summary": summary}


def _communities(ce: pd.DataFrame, alerts: set, sc: pd.DataFrame, log, min_size: int = 3,
                 min_alerts: int = 2, max_communities: int = 60):
    import igraph as ig

    names = pd.Index(pd.unique(pd.concat([ce["a"], ce["b"]])))
    idx = pd.Series(np.arange(len(names)), index=names)
    g = ig.Graph(n=len(names), edges=list(zip(idx[ce["a"]].to_numpy(), idx[ce["b"]].to_numpy())))
    g.es["weight"] = ce["n_tx"].astype(float).tolist()
    try:
        import leidenalg as la
        part = la.find_partition(g, la.ModularityVertexPartition, weights="weight", seed=42)
        memb, method = np.array(part.membership), "leiden"
    except ImportError:  # pragma: no cover
        memb, method = np.array(g.connected_components().membership), "componentes"
    m = pd.DataFrame({"acc": names, "comunidad": memb})
    m["alerta"] = m["acc"].isin(alerts)
    m = m.join(sc[["score_modelo", "label", "pattern"]], on="acc")
    st = m.groupby("comunidad").agg(tamano=("acc", "size"), alertas=("alerta", "sum"),
                                    puntaje_medio=("score_modelo", "mean"),
                                    puntaje_max=("score_modelo", "max"), con_lavado=("label", "sum"))
    st = st[(st["tamano"] >= min_size) & (st["alertas"] >= min_alerts)]
    st = st.sort_values(["alertas", "puntaje_medio"], ascending=False).head(max_communities)
    keep = set(st.index)
    m = m[m["comunidad"].isin(keep)]
    acc2c = m.set_index("acc")["comunidad"]
    ca, cb = ce["a"].map(acc2c), ce["b"].map(acc2c)
    inner = ce[(ca == cb) & ca.notna()].assign(comunidad=ca[(ca == cb) & ca.notna()].astype(int))
    st["relaciones"] = inner.groupby("comunidad").size().reindex(st.index).fillna(0).astype(int)
    st["patron_principal"] = (m[m["label"] == 1].groupby("comunidad")["pattern"]
                              .agg(lambda s: s.value_counts().index[0]).reindex(st.index).fillna("—"))
    st["desde"] = inner.groupby("comunidad")["first_ts"].min().reindex(st.index)
    st["hasta"] = inner.groupby("comunidad")["last_ts"].max().reindex(st.index)
    st = st.reset_index()
    # Heatmap: comunidad × ventana de 12 h (según la primera transferencia de cada relación)
    heat = (inner.assign(ventana=inner["first_ts"].dt.floor(f"{BUCKET_HOURS}h"))
            .groupby(["comunidad", "ventana"]).agg(relaciones=("n_tx", "size"), transferencias=("n_tx", "sum"),
                                                   monto=("total", "sum")).reset_index())
    log(f"Comunidades ({method}): {len(st)} con ≥{min_alerts} alertas · "
        f"{int(st['tamano'].sum()):,} cuentas")
    return m.reset_index(drop=True), st, inner.reset_index(drop=True), heat
