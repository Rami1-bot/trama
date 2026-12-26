"""Diagnóstico del lavado SIN patrón conocido (lo que el modelo v4 casi no detecta: 0,8 %).

Se corre en la ventana de VALIDACIÓN de HI-Medium. Compara tres grupos:
  normal · lavado con patrón (CYCLE, FAN-OUT, ...) · lavado sin patrón (laundering_other)

Para cada señal (las actuales y señales candidatas nuevas) mide su poder de separación con el
AUC: 0,5 = no separa nada; 1,0 = separa perfectamente. Se reporta 'AUC sin patrón' y
'AUC con patrón' para ver si el lavado sin patrón necesita señales distintas.

Ninguna decisión se toma aquí: solo se mide. Las señales que separen bien se prueban después en
el modelo, decidiendo en validación y midiendo una sola vez en LI-Medium.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import ibm_duck as D
from .ibm_model import NETWORK_FEATURES, OWN_FEATURES

NEW_FEATURES = [
    "n_formats", "share_cash", "share_cheque", "share_bitcoin", "share_credit_card", "share_wire",
    "share_reinvestment", "n_currencies", "cross_ccy_share", "night_share", "round_share",
    "n_cp_banks", "other_bank_share", "age_days", "active_days", "amt_cv",
]
ARTIFACT = ["share_ach"]  # se mide para comparar, pero no se usaría (artefacto del generador)


def extra_features(con, rel_path: str, accounts_path: str, w_start, w_end) -> pd.DataFrame:
    """Señales candidatas nuevas, por cuenta, en la ventana [w_start, w_end)."""
    ws, we = pd.Timestamp(w_start).isoformat(sep=" "), pd.Timestamp(w_end).isoformat(sep=" ")
    sql = f"""
    WITH r AS (SELECT * FROM read_parquet('{rel_path}') WHERE split <> 'out_of_period'),
    win AS (SELECT * FROM r WHERE timestamp >= TIMESTAMP '{ws}' AND timestamp < TIMESTAMP '{we}'),
    acc AS (SELECT * FROM read_parquet('{accounts_path}')),
    side AS (  -- cada transferencia vista desde las dos cuentas
      SELECT application_id AS a, related_application_id AS cp, * EXCLUDE (application_id,
             related_application_id) FROM win
      UNION ALL
      SELECT related_application_id, application_id, * EXCLUDE (application_id,
             related_application_id) FROM win),
    first_seen AS (SELECT a, min(t) AS first_ts FROM (
        SELECT application_id AS a, min(timestamp) AS t FROM r
          WHERE timestamp < TIMESTAMP '{we}' GROUP BY 1
        UNION ALL SELECT related_application_id, min(timestamp) FROM r
          WHERE timestamp < TIMESTAMP '{we}' GROUP BY 1) GROUP BY a)
    SELECT s.a AS application_id,
           count(DISTINCT s.rel_type) AS n_formats,
           avg(CAST(s.rel_type = 'Cash' AS DOUBLE)) AS share_cash,
           avg(CAST(s.rel_type = 'Cheque' AS DOUBLE)) AS share_cheque,
           avg(CAST(s.rel_type = 'Bitcoin' AS DOUBLE)) AS share_bitcoin,
           avg(CAST(s.rel_type = 'Credit Card' AS DOUBLE)) AS share_credit_card,
           avg(CAST(s.rel_type = 'Wire' AS DOUBLE)) AS share_wire,
           avg(CAST(s.rel_type = 'Reinvestment' AS DOUBLE)) AS share_reinvestment,
           avg(CAST(s.rel_type = 'ACH' AS DOUBLE)) AS share_ach,
           count(DISTINCT s.payment_currency) AS n_currencies,
           avg(CAST(s.payment_currency <> s.receiving_currency AS DOUBLE)) AS cross_ccy_share,
           avg(CAST(hour(s.timestamp) < 6 AS DOUBLE)) AS night_share,
           avg(CAST(s.amount_paid >= 100 AND s.amount_paid = round(s.amount_paid, -2) AS DOUBLE))
             AS round_share,
           count(DISTINCT cb.bank) AS n_cp_banks,
           avg(CAST(cb.bank <> ab.bank AS DOUBLE)) AS other_bank_share,
           date_diff('hour', any_value(fs.first_ts), TIMESTAMP '{ws}') / 24.0 AS age_days,
           count(DISTINCT date_trunc('day', s.timestamp)) AS active_days,
           stddev_pop(s.amount_paid) / nullif(avg(s.amount_paid), 0) AS amt_cv
    FROM side s
    LEFT JOIN acc ab ON ab.application_id = s.a
    LEFT JOIN acc cb ON cb.application_id = s.cp
    LEFT JOIN first_seen fs ON fs.a = s.a
    GROUP BY s.a
    """
    return con.execute(sql).df().set_index("application_id")


def auc(x: pd.Series, pos: pd.Series) -> float:
    """AUC de una señal para separar positivos de negativos (sin importar la dirección)."""
    x = x.astype(float)
    x = x.fillna(x.min() - 1 if x.notna().any() else 0)
    r = x.rank()
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    a = (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    return float(max(a, 1 - a))


def diagnose(cfg: dict, silver_dir, window: str = "val") -> dict:
    con = D.connect(cfg)
    rel = (silver_dir / "relations.parquet").as_posix()
    accp = (silver_dir / "accounts.parquet").as_posix()
    b = D.split_bounds(con, rel)
    ws, we = b[window][0], b[window][1] + pd.Timedelta(seconds=1)
    base = D.account_features(con, rel, ws, we, cfg)
    extra = extra_features(con, rel, accp, ws, we)
    f = base.join(extra, how="left")

    labels = pd.read_parquet(silver_dir / "labels.parquet", columns=["application_id", "pattern"]) \
        .set_index("application_id")["pattern"]
    pat = labels.reindex(f.index).fillna("normal")
    group = np.where(f["label"] == 0, "normal",
                     np.where(pat.isin(["laundering_other", "normal"]), "sin_patron", "con_patron"))
    f["grupo"] = group
    normal = f["grupo"] == "normal"

    rows = []
    for feat in OWN_FEATURES + NETWORK_FEATURES + NEW_FEATURES + ARTIFACT:
        sub_sp = f[normal | (f["grupo"] == "sin_patron")]
        sub_cp = f[normal | (f["grupo"] == "con_patron")]
        med = f.groupby("grupo")[feat].median()
        rows.append({
            "señal": feat,
            "tipo": "nueva" if feat in NEW_FEATURES else
                    ("artefacto" if feat in ARTIFACT else
                     ("red" if feat in NETWORK_FEATURES else "actual")),
            "AUC_sin_patron": round(auc(sub_sp[feat], sub_sp["grupo"] == "sin_patron"), 3),
            "AUC_con_patron": round(auc(sub_cp[feat], sub_cp["grupo"] == "con_patron"), 3),
            "mediana_normal": med.get("normal"),
            "mediana_sin_patron": med.get("sin_patron"),
            "mediana_con_patron": med.get("con_patron"),
        })
    table = pd.DataFrame(rows).sort_values("AUC_sin_patron", ascending=False).reset_index(drop=True)
    counts = f["grupo"].value_counts().to_dict()
    return {"ventana": window, "grupos": {k: int(v) for k, v in counts.items()},
            "señales": table.to_dict("records")}


def print_report(d: dict) -> None:
    g = d["grupos"]
    print(f"\n=== Lavado SIN patrón · diagnóstico en '{d['ventana']}' ===")
    print(f"  normales {g.get('normal', 0):,} · lavado con patrón {g.get('con_patron', 0):,} · "
          f"lavado sin patrón {g.get('sin_patron', 0):,}\n")
    print("  AUC: 0,50 = no separa · 0,60 débil · 0,70 útil · 0,80+ fuerte\n")
    print(f"  {'Señal':<22}{'tipo':<11}{'AUC sin patrón':>15}{'AUC con patrón':>15}"
          f"{'med. normal':>13}{'med. sin patr.':>15}{'med. con patr.':>15}")
    fmt = lambda v: "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3g}"  # noqa: E731
    for r in d["señales"]:
        print(f"  {r['señal']:<22}{r['tipo']:<11}{r['AUC_sin_patron']:>15.3f}{r['AUC_con_patron']:>15.3f}"
              f"{fmt(r['mediana_normal']):>13}{fmt(r['mediana_sin_patron']):>15}"
              f"{fmt(r['mediana_con_patron']):>15}")
