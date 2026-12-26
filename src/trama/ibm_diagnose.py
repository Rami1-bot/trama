"""Diagnóstico de señales en IBM AML: ¿qué separa de verdad las cuentas de lavado de las normales?

Se corre en la ventana de VALIDACIÓN (nunca en la de prueba), así ajustar el método no es trampa.

Para cada señal candidata se mide:
  % de cuentas de lavado que la tienen   vs   % de cuentas normales que la tienen
  lift = cuántas veces más frecuente es en lavado (lift > 1 → la señal ayuda)

Y para el filtro de legitimidad: qué porcentaje de las transferencias de lavado quedó
"explicado" (descartado). Si es alto, el filtro está escondiendo el lavado.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import ibm


def _lift_row(name: str, flag: pd.Series, positive: pd.Series, note: str = "") -> dict:
    flag = flag.reindex(positive.index, fill_value=False).astype(bool)
    p_pos = flag[positive].mean()
    p_neg = flag[~positive].mean()
    return {"señal": name, "%_lavado": round(100 * p_pos, 2), "%_normal": round(100 * p_neg, 2),
            "lift": round(p_pos / p_neg, 1) if p_neg > 0 else (None if p_pos == 0 else 999.0),
            "nota": note}


def diagnose(rel: pd.DataFrame, labels: pd.DataFrame, cfg: dict, window: str = "val") -> dict:
    order = ["train", "val", "test"]
    past = rel[rel["split"].isin(order[: order.index(window)] or ["train"])]
    win = rel[rel["split"] == window]

    hubs, thr = ibm.hub_accounts(past, cfg)
    legit = ibm.legit_context(past, cfg)
    edges = ibm.suspicious_edges(ibm.aggregate_edges(win), hubs, legit)
    truth = ibm.account_truth(win, labels)
    positive = truth["positive"]

    # ---------------- 1. ¿El filtro de legitimidad esconde el lavado?
    bad_pairs = win[win["is_laundering"] == 1][["application_id", "related_application_id"]] \
        .drop_duplicates().rename(columns={"application_id": "src", "related_application_id": "dst"})
    e_bad = edges.merge(bad_pairs, on=["src", "dst"])
    e_ok = edges.merge(bad_pairs, on=["src", "dst"], how="left", indicator=True)
    e_ok = e_ok[e_ok["_merge"] == "left_only"]
    filt = {}
    for col, label in [("known_pair", "relación conocida"), ("to_merchant", "va a un comercio"),
                       ("hub", "toca un hub"), ("unexplained", "SIN explicación (queda)")]:
        filt[label] = {"%_aristas_lavado": round(100 * e_bad[col].mean(), 1),
                       "%_aristas_normales": round(100 * e_ok[col].mean(), 1)}

    # ---------------- 2. Señales por cuenta
    deg = ibm.account_degrees(edges)
    out_deg = edges.groupby("src")["dst"].nunique()
    in_deg = edges.groupby("dst")["src"].nunique()
    new_deg = pd.concat([edges[~edges["known_pair"]].groupby("src")["dst"].nunique(),
                         edges[~edges["known_pair"]].groupby("dst")["src"].nunique()]
                        ).groupby(level=0).sum()
    w = win.assign(cross_ccy=win["payment_currency"] != win["receiving_currency"]
                   if "receiving_currency" in win else False)
    acc_any = lambda mask: pd.Index(pd.concat([w.loc[mask, "application_id"],  # noqa: E731
                                               w.loc[mask, "related_application_id"]]).unique())
    big = w["amount_paid"] > w["amount_paid"].quantile(0.99)

    ue = edges[edges["unexplained"]]
    pairs = set(zip(np.minimum(ue["src"], ue["dst"]), np.maximum(ue["src"], ue["dst"])))
    motifs = ibm.motif_features(win, pairs, cfg)
    nh = edges[~edges["hub"]]  # sin hubs (una planilla haría el cálculo muy lento y no aporta)
    all_pairs = set(zip(np.minimum(nh["src"], nh["dst"]), np.maximum(nh["src"], nh["dst"])))
    motifs_all = ibm.motif_features(win, all_pairs, cfg)   # sin filtro de legitimidad
    seeds = ibm.seed_accounts(motifs, cfg)

    idx = positive.index
    s = lambda x: pd.Series(True, index=x)  # noqa: E731
    rows = [
        _lift_row("es hub (pasado)", s(pd.Index(list(hubs))), positive),
        _lift_row("es comercio (pasado)", s(pd.Index(list(legit["merchants"]))), positive),
        _lift_row("envía y recibe en la ventana", (out_deg.reindex(idx) > 0) & (in_deg.reindex(idx) > 0),
                  positive),
        _lift_row("≥ 3 contrapartes", deg.reindex(idx) >= 3, positive),
        _lift_row("≥ 5 contrapartes", deg.reindex(idx) >= 5, positive),
        _lift_row("≥ 10 contrapartes", deg.reindex(idx) >= 10, positive),
        _lift_row("≥ 2 contrapartes NUEVAS", new_deg.reindex(idx) >= 2, positive),
        _lift_row("≥ 5 contrapartes NUEVAS", new_deg.reindex(idx) >= 5, positive),
        _lift_row("abanico de salida en ráfaga ≥ 3", motifs_all["fan_out_burst"] >= 3, positive,
                  "sin filtro"),
        _lift_row("abanico de entrada en ráfaga ≥ 3", motifs_all["fan_in_burst"] >= 3, positive,
                  "sin filtro"),
        _lift_row("cuenta puente (≤ 48 h)", motifs_all["flow_through"] == 1, positive, "sin filtro"),
        _lift_row("semilla TRAMA actual", s(pd.Index(list(seeds))), positive, "con filtro"),
        _lift_row("monto en el 1 % más alto", s(acc_any(big)), positive),
        _lift_row("cambio de moneda", s(acc_any(w["cross_ccy"])), positive),
        _lift_row("usa ACH", s(acc_any(w["rel_type"] == "ACH")), positive, "artefacto"),
        _lift_row("usa Bitcoin", s(acc_any(w["rel_type"] == "Bitcoin")), positive),
    ]
    table = pd.DataFrame(rows).sort_values("lift", ascending=False, na_position="last")

    # ---------------- 3. ¿Los montos del lavado se parecen? ¿Qué tan rápido se mueven?
    lav = win[win["is_laundering"] == 1].sort_values("timestamp")
    norm = win[win["is_laundering"] == 0].sample(min(200_000, (win["is_laundering"] == 0).sum()),
                                                 random_state=0).sort_values("timestamp")

    def cv_by_sender(df):
        g = df.groupby("application_id")["amount_paid"]
        cv = (g.std(ddof=0) / g.mean())[g.size() >= 2]
        return round(float(cv.median()), 3) if len(cv) else None

    def gap_hours(df):
        gaps = df.groupby("application_id")["timestamp"].diff().dt.total_seconds() / 3600
        return round(float(gaps.median()), 1) if gaps.notna().any() else None

    amounts = {
        "monto_mediano_lavado": round(float(lav["amount_paid"].median()), 2),
        "monto_mediano_normal": round(float(norm["amount_paid"].median()), 2),
        "variación_de_montos_por_emisor_lavado (CV)": cv_by_sender(lav),
        "variación_de_montos_por_emisor_normal (CV)": cv_by_sender(norm),
        "horas_entre_envíos_lavado (mediana)": gap_hours(lav),
        "horas_entre_envíos_normal (mediana)": gap_hours(norm),
    }
    return {"ventana": window, "cuentas_activas": int(len(truth)),
            "cuentas_con_lavado": int(positive.sum()), "umbral_hub": thr,
            "filtro_legitimidad": filt, "señales": table.to_dict("records"), "montos_y_tiempos": amounts}


def print_report(d: dict) -> None:
    print(f"\n=== Diagnóstico de señales · ventana '{d['ventana']}' ===")
    print(f"  {d['cuentas_activas']:,} cuentas activas · {d['cuentas_con_lavado']:,} con lavado\n")
    print("  1) ¿El filtro de legitimidad esconde el lavado?")
    print(f"     {'Motivo':<28}{'% aristas lavado':>18}{'% aristas normales':>20}")
    for k, v in d["filtro_legitimidad"].items():
        print(f"     {k:<28}{v['%_aristas_lavado']:>17.1f}%{v['%_aristas_normales']:>19.1f}%")
    print("\n  2) ¿Qué señales separan lavado de normal? (lift > 1 ayuda; > 5 es fuerte)")
    print(f"     {'Señal':<36}{'% lavado':>10}{'% normal':>10}{'lift':>8}  nota")
    for r in d["señales"]:
        lift = "—" if r["lift"] is None or r["lift"] != r["lift"] else r["lift"]
        print(f"     {r['señal']:<36}{r['%_lavado']:>9.2f}%{r['%_normal']:>9.2f}%{lift:>8}  {r['nota']}")
    print("\n  3) Montos y tiempos")
    for k, v in d["montos_y_tiempos"].items():
        print(f"     {k:<46} {v}")
