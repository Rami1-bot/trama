"""IBM AML a escala con DuckDB: procesa decenas de millones de filas con memoria limitada.

pandas carga todo en RAM; DuckDB lee por partes y, si se llena la memoria, usa el disco.
Este módulo replica EXACTAMENTE la lógica de la versión pandas (ingest_ibm_aml.to_silver e
ibm_model.account_features); hay una prueba que lo verifica.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from .privacy import get_salt, pseudonymize

RAW_COLUMNS = ["ts_raw", "from_bank", "from_account", "to_bank", "to_account", "amount_received",
               "receiving_currency", "amount_paid", "payment_currency", "payment_format",
               "is_laundering"]


def connect(cfg: dict) -> duckdb.DuckDBPyConnection:
    s = cfg["ibm_aml"]["scale"]
    tmp = Path(cfg["paths"]["bronze"]).parent / "duckdb_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit = '{s['memory_limit']}'")
    con.execute(f"SET threads = {int(s['threads'])}")
    con.execute(f"SET temp_directory = '{tmp.as_posix()}'")
    con.execute("SET preserve_insertion_order = false")
    return con


# --------------------------------------------------------------------------- Silver

def to_silver(cfg: dict, size: str, bronze_dir: Path, silver_dir: Path, patterns: pd.DataFrame,
              con: duckdb.DuckDBPyConnection | None = None) -> dict:
    """CSV de Bronze → Silver (relations, accounts, labels, cleaning_report) sin cargarlo en RAM."""
    con = con or connect(cfg)
    salt = get_salt(cfg).replace("'", "''")
    p = cfg["ibm_aml"]
    start, end = p["primary_period"][size]
    silver_dir.mkdir(parents=True, exist_ok=True)
    csv = (bronze_dir / f"{size}_Trans.csv").as_posix()

    con.execute(f"""
        CREATE OR REPLACE TEMP VIEW raw AS
        SELECT strptime(ts_raw, '%Y/%m/%d %H:%M') AS ts,
               'acc_' || substr(sha256('{salt}|' || from_bank || '|' || from_account), 1, 16) AS src,
               'acc_' || substr(sha256('{salt}|' || to_bank || '|' || to_account), 1, 16) AS dst,
               from_bank, to_bank,
               CAST(amount_paid AS DOUBLE) AS amount_paid, payment_currency,
               CAST(amount_received AS DOUBLE) AS amount_received, receiving_currency,
               payment_format AS rel_type, CAST(is_laundering AS INTEGER) AS is_laundering
        FROM read_csv('{csv}', header = true, all_varchar = true, names = {RAW_COLUMNS})
    """)
    # Cortes de tiempo: cuantiles sobre lo que está dentro del periodo (sin autotransferencias)
    q_train, q_val = con.execute(f"""
        SELECT quantile_cont(epoch_us(ts), {p['split'][0]}),
               quantile_cont(epoch_us(ts), {p['split'][0] + p['split'][1]})
        FROM raw WHERE src <> dst AND ts >= TIMESTAMP '{start}'
                   AND ts < TIMESTAMP '{end}' + INTERVAL 1 DAY
    """).fetchone()
    rel_path = (silver_dir / "relations.parquet").as_posix()
    con.execute(f"""
        COPY (
          SELECT src AS application_id, dst AS related_application_id, rel_type, ts AS timestamp,
                 amount_paid, payment_currency, amount_received, receiving_currency, is_laundering,
                 CASE WHEN ts < TIMESTAMP '{start}' OR ts >= TIMESTAMP '{end}' + INTERVAL 1 DAY
                        THEN 'out_of_period'
                      WHEN epoch_us(ts) <= {q_train} THEN 'train'
                      WHEN epoch_us(ts) <= {q_val} THEN 'val'
                      ELSE 'test' END AS split
          FROM raw WHERE src <> dst
        ) TO '{rel_path}' (FORMAT PARQUET)
    """)

    # Cuentas y etiquetas (una cuenta es positiva si participa en lavado, en cualquier fila)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE accounts AS
        SELECT application_id, any_value(bank) AS bank FROM (
          SELECT src AS application_id, from_bank AS bank FROM raw
          UNION ALL SELECT dst, to_bank FROM raw) GROUP BY application_id
    """)
    con.execute("""
        CREATE OR REPLACE TEMP TABLE labels AS
        SELECT a.application_id,
               CAST(l.application_id IS NOT NULL AS INTEGER) AS is_fraud,
               CASE WHEN l.application_id IS NOT NULL THEN 'laundering_other' ELSE 'normal' END
                 AS pattern,
               false AS holdout
        FROM accounts a LEFT JOIN (
          SELECT src AS application_id FROM raw WHERE is_laundering = 1
          UNION SELECT dst FROM raw WHERE is_laundering = 1) l USING (application_id)
    """)
    if not patterns.empty:
        pat = _first_pattern_by_account(patterns, get_salt(cfg))
        con.register("pat", pat)
        con.execute("""UPDATE labels SET pattern = pat.pattern FROM pat
                       WHERE labels.application_id = pat.application_id""")
    con.execute(f"COPY accounts TO '{(silver_dir / 'accounts.parquet').as_posix()}' (FORMAT PARQUET)")
    con.execute(f"COPY labels TO '{(silver_dir / 'labels.parquet').as_posix()}' (FORMAT PARQUET)")

    # Reporte de limpieza
    n0, n_self, self_l = con.execute("""SELECT count(*), count(*) FILTER (src = dst),
        coalesce(sum(is_laundering) FILTER (src = dst), 0) FROM raw""").fetchone()
    by_split = con.execute(f"""SELECT split, count(*), sum(is_laundering)
        FROM read_parquet('{rel_path}') GROUP BY split""").fetchall()
    oop = next(((n, lav) for s, n, lav in by_split if s == "out_of_period"), (0, 0))
    to_ts = lambda us: str(pd.Timestamp(int(us), unit="us"))  # noqa: E731
    report = {
        "transferencias_originales": int(n0), "autotransferencias_quitadas": int(n_self),
        "autotransferencias_con_lavado": int(self_l), "fuera_de_periodo": int(oop[0]),
        "fuera_de_periodo_con_lavado_%": round(100 * oop[1] / oop[0], 1) if oop[0] else None,
        "periodo_principal": [start, end],
        "cortes_de_tiempo": {"train_hasta": to_ts(q_train), "val_hasta": to_ts(q_val)},
        "por_split": {s: {"transferencias": int(n), "con_lavado": int(lav)} for s, n, lav in by_split},
        "motor": "duckdb",
    }
    return report


def _first_pattern_by_account(patterns: pd.DataFrame, salt: str) -> pd.DataFrame:
    """Mismo criterio que la versión pandas: el primer patrón en que aparece cada cuenta."""
    acc = pd.concat([patterns[["from_key", "pattern"]].set_axis(["key", "pattern"], axis=1),
                     patterns[["to_key", "pattern"]].set_axis(["key", "pattern"], axis=1)])
    acc["application_id"] = ["acc_" + pseudonymize(k, salt) for k in acc["key"]]
    return acc.drop_duplicates("application_id")[["application_id", "pattern"]]


# --------------------------------------------------------------------------- variables

def split_bounds(con: duckdb.DuckDBPyConnection, rel_path: str) -> dict:
    rows = con.execute(f"""SELECT split, min(timestamp), max(timestamp)
        FROM read_parquet('{rel_path}') WHERE split <> 'out_of_period' GROUP BY split""").fetchall()
    return {s: (pd.Timestamp(a), pd.Timestamp(b)) for s, a, b in rows}


def account_features(con: duckdb.DuckDBPyConnection, rel_path: str, w_start, w_end,
                     cfg: dict) -> pd.DataFrame:
    """Equivalente a ibm_model.account_features, calculado en DuckDB."""
    p = cfg["ibm_aml"]
    lb = int(p["model"]["lookback_days"])
    ws, we = pd.Timestamp(w_start).isoformat(sep=" "), pd.Timestamp(w_end).isoformat(sep=" ")
    q_hub, q_mer = p["hub_degree_quantile"], p["merchant_quantile"]
    hub_min, mer_min = p["hub_min_degree"], p["merchant_min_in_degree"]
    sql = f"""
    WITH r AS (SELECT * FROM read_parquet('{rel_path}') WHERE split <> 'out_of_period'),
    win AS (SELECT * FROM r WHERE timestamp >= TIMESTAMP '{ws}' AND timestamp < TIMESTAMP '{we}'),
    hist AS (SELECT * FROM r WHERE timestamp >= TIMESTAMP '{ws}' - INTERVAL {lb} DAY
                               AND timestamp < TIMESTAMP '{ws}'),
    pairs AS (SELECT DISTINCT application_id AS s, related_application_id AS d FROM win),
    known AS (SELECT DISTINCT least(application_id, related_application_id) AS u,
                              greatest(application_id, related_application_id) AS v FROM hist),
    pairs_new AS (SELECT p.s, p.d, k.u IS NULL AS new FROM pairs p
                  LEFT JOIN known k ON k.u = least(p.s, p.d) AND k.v = greatest(p.s, p.d)),
    long AS (SELECT DISTINCT ON (acc, cp) acc, cp, new FROM (
               SELECT s AS acc, d AS cp, new FROM pairs_new
               UNION ALL SELECT d, s, new FROM pairs_new)),
    base AS (SELECT acc, count(*) AS deg, sum(CAST(new AS INTEGER)) AS new_cp FROM long GROUP BY acc),
    outd AS (SELECT s AS acc, count(*) AS out_deg FROM pairs GROUP BY s),
    ind AS (SELECT d AS acc, count(*) AS in_deg FROM pairs GROUP BY d),
    txo AS (SELECT application_id AS acc, count(*) AS n_tx_out, max(amount_paid) AS mx_o,
                   sum(amount_paid) AS tot_o FROM win GROUP BY 1),
    txi AS (SELECT related_application_id AS acc, count(*) AS n_tx_in, max(amount_paid) AS mx_i,
                   sum(amount_paid) AS tot_i FROM win GROUP BY 1),
    hlong AS (SELECT application_id AS acc, related_application_id AS cp FROM hist
              UNION ALL SELECT related_application_id, application_id FROM hist),
    hdeg AS (SELECT acc, count(DISTINCT cp) AS hist_deg FROM hlong GROUP BY acc),
    hmax AS (SELECT acc, max(a) AS hist_max FROM (
               SELECT application_id AS acc, amount_paid AS a FROM hist
               UNION ALL SELECT related_application_id, amount_paid FROM hist) GROUP BY acc),
    dout AS (SELECT acc, max(n) AS max_daily_out_cp FROM (
               SELECT application_id AS acc, date_trunc('day', timestamp) AS dd,
                      count(DISTINCT related_application_id) AS n FROM win GROUP BY 1, 2) GROUP BY acc),
    din AS (SELECT acc, max(n) AS max_daily_in_cp FROM (
               SELECT related_application_id AS acc, date_trunc('day', timestamp) AS dd,
                      count(DISTINCT application_id) AS n FROM win GROUP BY 1, 2) GROUP BY acc),
    hub_deg AS (SELECT acc, sum(n) AS dg FROM (
               SELECT application_id AS acc, count(DISTINCT related_application_id) AS n
                 FROM hist GROUP BY 1
               UNION ALL SELECT related_application_id, count(DISTINCT application_id)
                 FROM hist GROUP BY 1) GROUP BY acc),
    hub_thr AS (SELECT greatest({hub_min}, CAST(floor(quantile_cont(dg, {q_hub})) AS BIGINT)) AS t
                FROM hub_deg),
    hubs AS (SELECT acc FROM hub_deg, hub_thr WHERE dg > t),
    mer_deg AS (SELECT related_application_id AS acc, count(DISTINCT application_id) AS dg
                FROM hist GROUP BY 1),
    mer_thr AS (SELECT greatest({mer_min}, quantile_cont(dg, {q_mer})) AS t FROM mer_deg),
    merchants AS (SELECT acc FROM mer_deg, mer_thr WHERE dg >= t),
    bad AS (SELECT application_id AS acc FROM win WHERE is_laundering = 1
            UNION SELECT related_application_id FROM win WHERE is_laundering = 1),
    f AS (
      SELECT b.acc AS application_id, b.deg, b.new_cp, coalesce(o.out_deg, 0) AS out_deg,
             coalesce(i.in_deg, 0) AS in_deg, coalesce(to_.n_tx_out, 0) AS n_tx_out,
             coalesce(ti.n_tx_in, 0) AS n_tx_in, b.new_cp / b.deg AS new_share, h.hist_deg,
             CAST(h.hist_deg IS NULL AS INTEGER) AS no_history,
             coalesce(dout.max_daily_out_cp, 0) AS max_daily_out_cp,
             coalesce(din.max_daily_in_cp, 0) AS max_daily_in_cp,
             coalesce(ln(1 + to_.mx_o), 0) AS log_max_out_amt,
             coalesce(ln(1 + ti.mx_i), 0) AS log_max_in_amt,
             coalesce(ln(1 + to_.tot_o), 0) AS log_total_out,
             coalesce(ln(1 + ti.tot_i), 0) AS log_total_in,
             ln(1 + greatest(coalesce(to_.mx_o, ti.mx_i), coalesce(ti.mx_i, to_.mx_o)))
               - ln(1 + hm.hist_max) AS amt_vs_hist,
             -- ojo: least/greatest de DuckDB ignoran NULL; se exige que existan ambos lados
             CASE WHEN ti.tot_i IS NOT NULL AND to_.tot_o IS NOT NULL
                  THEN least(ti.tot_i, to_.tot_o) / greatest(ti.tot_i, to_.tot_o) END AS flow_ratio,
             CAST(ti.tot_i IS NOT NULL AND to_.tot_o IS NOT NULL AS INTEGER) AS sends_and_receives,
             CAST(hb.acc IS NOT NULL AS INTEGER) AS hub_past,
             CAST(m.acc IS NOT NULL AS INTEGER) AS merchant_past,
             CAST(bd.acc IS NOT NULL AS INTEGER) AS label
      FROM base b
      LEFT JOIN outd o USING (acc) LEFT JOIN ind i USING (acc)
      LEFT JOIN txo to_ USING (acc) LEFT JOIN txi ti USING (acc)
      LEFT JOIN hdeg h USING (acc) LEFT JOIN hmax hm USING (acc)
      LEFT JOIN dout USING (acc) LEFT JOIN din USING (acc)
      LEFT JOIN hubs hb USING (acc) LEFT JOIN merchants m USING (acc) LEFT JOIN bad bd USING (acc)
    ),
    nb AS (
      SELECT l.acc, avg(f.new_cp) AS nb_mean_new_cp, max(f.new_cp) AS nb_max_new_cp,
             avg(CAST(f.new_cp >= 2 AS INTEGER)) AS nb_share_new2, avg(f.deg) AS nb_mean_deg,
             max(f.deg) AS nb_max_deg,
             avg(CASE WHEN f.n_tx_out > 0 THEN f.log_max_out_amt END) AS nb_mean_log_max_amt,
             avg(f.hub_past) AS nb_share_hub
      FROM long l JOIN f ON f.application_id = l.cp GROUP BY l.acc
    )
    SELECT f.*, coalesce(nb.nb_mean_new_cp, 0) AS nb_mean_new_cp,
           coalesce(nb.nb_max_new_cp, 0) AS nb_max_new_cp,
           coalesce(nb.nb_share_new2, 0) AS nb_share_new2, coalesce(nb.nb_mean_deg, 0) AS nb_mean_deg,
           coalesce(nb.nb_max_deg, 0) AS nb_max_deg,
           coalesce(nb.nb_mean_log_max_amt, 0) AS nb_mean_log_max_amt,
           coalesce(nb.nb_share_hub, 0) AS nb_share_hub
    FROM f LEFT JOIN nb ON nb.acc = f.application_id
    """
    df = con.execute(sql).df().set_index("application_id")
    return df
