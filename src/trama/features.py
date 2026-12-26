"""Variables de riesgo por caso (una fila por comunidad)."""

from __future__ import annotations

import math

import networkx as nx
import numpy as np
import pandas as pd

from .legitimacy import legitimacy_for_case


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def _max_in_window(dates: pd.Series, days: int) -> int:
    t = np.sort(dates.values.astype("datetime64[s]").astype(np.int64))
    window = days * 86400
    best, j = 0, 0
    for i in range(len(t)):
        while t[i] - t[j] > window:
            j += 1
        best = max(best, i - j + 1)
    return best


def _has_cycle(rel: pd.DataFrame) -> int:
    if rel.empty:
        return 0
    g = nx.DiGraph()
    g.add_edges_from(zip(rel["application_id"], rel["related_application_id"]))
    return int(any(len(c) >= 3 for c in nx.strongly_connected_components(g)))


def build_case_features(cases: pd.DataFrame, applications: pd.DataFrame, edges: pd.DataFrame,
                        relations: pd.DataFrame, labels: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    p = cfg["pipeline"]
    n_total = len(applications)
    apps = applications.merge(cases, on="application_id")
    apps["geo_km"] = haversine_km(apps["home_lat"], apps["home_lon"], apps["gps_lat"], apps["gps_lon"])
    apps["new_identity"] = ((apps["phone_age_days"] < p["new_identity_days"])
                            | (apps["device_age_days"] < p["new_identity_days"])).astype(int)

    e = edges.merge(cases, on="application_id")
    case_of = dict(zip(cases["application_id"], cases["case_id"]))
    rel = relations.assign(c1=relations["application_id"].map(case_of),
                           c2=relations["related_application_id"].map(case_of))
    rel = rel[rel["c1"].notna() & (rel["c1"] == rel["c2"])]
    lab = labels.merge(cases, on="application_id")

    empty_e, empty_rel = e.iloc[0:0], rel.iloc[0:0]
    e_by_case = dict(tuple(e.groupby("case_id")))
    rel_by_case = dict(tuple(rel.groupby("c1")))
    lab_by_case = dict(tuple(lab.groupby("case_id")))

    rows = []
    for case_id, members in apps.groupby("case_id"):
        ce = e_by_case.get(case_id, empty_e)
        # vínculos internos: datos compartidos por 2+ miembros del caso
        counts = ce.groupby(["attr_type", "attr_key"])["application_id"].transform("nunique")
        internal = ce[counts >= 2]
        crel = rel_by_case.get(case_id, empty_rel)
        dev = internal[internal["attr_type"] == "device"]
        n = len(members)

        row = {
            "case_id": case_id,
            "n_apps": n,
            "max_ids_per_device": int(dev.groupby("attr_key")["application_id"].nunique().max())
            if not dev.empty else 1,
            "n_shared_attrs": int(internal[["attr_type", "attr_key"]].drop_duplicates().shape[0]),
            "burst_max": _max_in_window(members["applied_at"], p["burst_window_days"]),
            "span_days": float((members["applied_at"].max() - members["applied_at"].min()).days),
            "ref_cycle": _has_cycle(crel),
            "ref_density": len(crel) / n,
            "mean_rarity": float(internal["weight"].mean()) if not internal.empty else 0.0,
            "max_rarity": float(internal["weight"].max()) if not internal.empty else 0.0,
            "geo_mismatch_share": float((members["geo_km"] > p["geo_mismatch_km"]).mean()),
            "new_identity_share": float(members["new_identity"].mean()),
            "total_amount": float(members["amount"].sum()),
        }
        row["burst_share"] = row["burst_max"] / n
        row["rarity_norm"] = min(1.0, row["mean_rarity"] / math.log(n_total))
        row.update(legitimacy_for_case(members, internal, crel, cfg))

        # Etiquetas (solo para evaluar; NO son variables del modelo)
        cl = lab_by_case[case_id]
        row["fraud_share"] = float(cl["is_fraud"].mean())
        row["is_fraud_case"] = int(row["fraud_share"] >= 0.5)
        row["dominant_pattern"] = cl["pattern"].mode().iat[0]
        row["holdout"] = bool(cl["holdout"].any())
        rows.append(row)
    return pd.DataFrame(rows)


LABEL_COLUMNS = ["fraud_share", "is_fraud_case", "dominant_pattern", "holdout"]
