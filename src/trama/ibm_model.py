"""TRAMA v2 para IBM AML: modelo por cuenta con señales de la propia cuenta y de su red.

Diseño basado en el diagnóstico (ventana de validación), no en supuestos:
  ✓ relaciones NUEVAS (contrapartes que no aparecen en la historia)   lift 6,6 – 14,2
  ✓ número de contrapartes                                            lift 3,0 – 10,7
  ✓ abanico en ráfaga (sin exigir montos parecidos)                    lift 2,8 – 9,3
  ✓ hub / comercio en el pasado como SEÑAL (no como filtro)            lift 20 – 79
  ✓ tamaño de los montos                                              mediana 7× mayor
  ✗ montos parecidos, rapidez, cuenta puente, moneda                  no separan
  ✗ formato de pago (ACH)                                             artefacto del generador

Aporte de red: cada cuenta recibe también las señales de sus contrapartes ("dime con quién
te relacionas"). Se mide su aporte con una ablación (modelo con y sin variables de red).

Sin trampa:
  - Todas las ventanas tienen la misma duración y la misma historia (lookback fijo).
  - Se entrena con ventanas del periodo de entrenamiento, se ajusta con validación y la prueba
    se mide UNA sola vez, con el mismo presupuesto de alertas que las reglas simples.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import ibm

OWN_FEATURES = [
    "deg", "out_deg", "in_deg", "n_tx_out", "n_tx_in", "new_cp", "new_share", "hist_deg",
    "no_history", "max_daily_out_cp", "max_daily_in_cp", "log_max_out_amt", "log_max_in_amt",
    "log_total_out", "log_total_in", "amt_vs_hist", "flow_ratio", "sends_and_receives",
    "hub_past", "merchant_past",
]
NETWORK_FEATURES = [
    "nb_mean_new_cp", "nb_max_new_cp", "nb_share_new2", "nb_mean_deg", "nb_max_deg",
    "nb_mean_log_max_amt", "nb_share_hub",
]


# --------------------------------------------------------------------------- ventanas

def make_windows(rel: pd.DataFrame, cfg: dict) -> dict[str, list[tuple]]:
    """Ventanas (inicio, fin) de igual duración. La de prueba y la de validación son las del
    split temporal; las de entrenamiento se deslizan hacia atrás dentro del periodo de train."""
    r = rel[rel["split"] != "out_of_period"]
    t = {s: (g["timestamp"].min(), g["timestamp"].max()) for s, g in r.groupby("split")}
    length = t["test"][1] - t["test"][0]
    start = r["timestamp"].min()
    min_hist = pd.Timedelta(days=cfg["ibm_aml"]["model"]["min_history_days"])
    train_windows, end = [], t["val"][0]
    while end - length >= start + min_hist:
        train_windows.append((end - length, end))
        end = end - length
    return {"train": train_windows, "val": [(t["val"][0], t["val"][1] + pd.Timedelta(seconds=1))],
            "test": [(t["test"][0], t["test"][1] + pd.Timedelta(seconds=1))]}


# --------------------------------------------------------------------------- variables

def _undirected_pairs(df: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    x, y = df[a].to_numpy(), df[b].to_numpy()
    return pd.DataFrame({"u": np.minimum(x, y), "v": np.maximum(x, y)})


def account_features(rel: pd.DataFrame, w_start, w_end, cfg: dict) -> pd.DataFrame:
    """Variables de cada cuenta activa en la ventana [w_start, w_end), usando como historia los
    `lookback_days` anteriores. También devuelve la etiqueta (solo para entrenar/evaluar)."""
    lookback = pd.Timedelta(days=cfg["ibm_aml"]["model"]["lookback_days"])
    r = rel[rel["split"] != "out_of_period"]
    win = r[(r["timestamp"] >= w_start) & (r["timestamp"] < w_end)]
    hist = r[(r["timestamp"] >= w_start - lookback) & (r["timestamp"] < w_start)]
    src, dst = "application_id", "related_application_id"

    # --- contrapartes en la ventana y si son nuevas
    pairs = win[[src, dst]].drop_duplicates()
    known = _undirected_pairs(hist[[src, dst]].drop_duplicates(), src, dst).drop_duplicates()
    known["known"] = True
    up = _undirected_pairs(pairs, src, dst)
    pairs = pairs.assign(u=up["u"].values, v=up["v"].values).merge(known, on=["u", "v"], how="left")
    pairs["new"] = pairs["known"].isna()
    long = pd.concat([pairs[[src, dst, "new"]].rename(columns={src: "acc", dst: "cp"}),
                      pairs[[dst, src, "new"]].rename(columns={dst: "acc", src: "cp"})])
    long = long.drop_duplicates(["acc", "cp"])
    f = long.groupby("acc").agg(deg=("cp", "size"), new_cp=("new", "sum"))
    f["out_deg"] = pairs.groupby(src)[dst].nunique()
    f["in_deg"] = pairs.groupby(dst)[src].nunique()
    f["n_tx_out"] = win.groupby(src).size()
    f["n_tx_in"] = win.groupby(dst).size()
    f["new_share"] = f["new_cp"] / f["deg"]

    # --- historia de la cuenta
    hist_long = pd.concat([hist[[src, dst]].set_axis(["acc", "cp"], axis=1),
                           hist[[dst, src]].set_axis(["acc", "cp"], axis=1)])
    f["hist_deg"] = hist_long.groupby("acc")["cp"].nunique()
    f["no_history"] = f["hist_deg"].isna().astype(int)

    # --- abanicos en ráfaga: máximo de contrapartes distintas en un mismo día (sin exigir montos)
    day = win["timestamp"].dt.floor("D")
    f["max_daily_out_cp"] = win.assign(d=day).groupby([src, "d"])[dst].nunique().groupby(level=0).max()
    f["max_daily_in_cp"] = win.assign(d=day).groupby([dst, "d"])[src].nunique().groupby(level=0).max()

    # --- montos
    f["log_max_out_amt"] = np.log1p(win.groupby(src)["amount_paid"].max())
    f["log_max_in_amt"] = np.log1p(win.groupby(dst)["amount_paid"].max())
    tot_out, tot_in = win.groupby(src)["amount_paid"].sum(), win.groupby(dst)["amount_paid"].sum()
    f["log_total_out"], f["log_total_in"] = np.log1p(tot_out), np.log1p(tot_in)
    hist_max = pd.concat([hist.groupby(src)["amount_paid"].max(),
                          hist.groupby(dst)["amount_paid"].max()]).groupby(level=0).max()
    win_max = pd.concat([win.groupby(src)["amount_paid"].max(),
                         win.groupby(dst)["amount_paid"].max()]).groupby(level=0).max()
    f["amt_vs_hist"] = np.log1p(win_max.reindex(f.index)) - np.log1p(hist_max.reindex(f.index))
    both = pd.concat([tot_in.rename("i"), tot_out.rename("o")], axis=1).reindex(f.index)
    f["flow_ratio"] = (np.minimum(both["i"], both["o"]) / np.maximum(both["i"], both["o"]))
    f["sends_and_receives"] = both.notna().all(axis=1).astype(int)

    # --- hub y comercio (calculados con la historia) como SEÑALES
    hubs, _ = ibm.hub_accounts(hist, cfg) if len(hist) else (set(), 0)
    merchants = ibm.merchant_accounts(hist, cfg) if len(hist) else set()
    f["hub_past"] = f.index.isin(hubs).astype(int)
    f["merchant_past"] = f.index.isin(merchants).astype(int)

    # --- variables de red: señales de las contrapartes
    nb = long.merge(f[["new_cp", "deg", "log_max_out_amt", "hub_past"]], left_on="cp",
                    right_index=True, how="left")
    nb["new2"] = nb["new_cp"] >= 2
    g = nb.groupby("acc")
    f["nb_mean_new_cp"] = g["new_cp"].mean()
    f["nb_max_new_cp"] = g["new_cp"].max()
    f["nb_share_new2"] = g["new2"].mean()
    f["nb_mean_deg"] = g["deg"].mean()
    f["nb_max_deg"] = g["deg"].max()
    f["nb_mean_log_max_amt"] = g["log_max_out_amt"].mean()
    f["nb_share_hub"] = g["hub_past"].mean()

    # --- etiqueta (solo para entrenar y evaluar; nunca es variable)
    bad = win[win["is_laundering"] == 1]
    f["label"] = f.index.isin(set(bad[src]) | set(bad[dst])).astype(int)
    f = f.fillna({c: 0 for c in OWN_FEATURES + NETWORK_FEATURES if c not in
                  ("flow_ratio", "amt_vs_hist", "hist_deg")})
    f.index.name = "application_id"
    return f


def build_dataset(rel: pd.DataFrame, windows: list[tuple], cfg: dict) -> pd.DataFrame:
    return pd.concat([account_features(rel, s, e, cfg).assign(window=str(s)) for s, e in windows])


# --------------------------------------------------------------------------- modelo

def train_lgbm(train: pd.DataFrame, val: pd.DataFrame, features: list[str], seed: int,
               n_estimators: int = 2000, learning_rate: float = 0.03, n_jobs: int = -1):
    import lightgbm as lgb

    # OJO (error corregido): antes LightGBM vigilaba también 'binary_logloss', que se agrega por
    # defecto. Con scale_pos_weight, el logloss de validación empeora desde la 2.ª iteración aunque
    # el ranking mejore, y la parada temprana cortaba en la iteración 1. Ahora la ÚNICA métrica
    # es average_precision, que mide lo que importa: ordenar bien a las cuentas de lavado.
    pos = train["label"].sum()
    model = lgb.LGBMClassifier(
        n_estimators=n_estimators, learning_rate=learning_rate, num_leaves=31, n_jobs=n_jobs, min_child_samples=50,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, metric="average_precision",
        scale_pos_weight=(len(train) - pos) / max(pos, 1), random_state=seed, verbose=-1)
    model.fit(train[features], train["label"], eval_set=[(val[features], val["label"])],
              callbacks=[lgb.early_stopping(100, first_metric_only=True, verbose=False)])
    return model


def wilson_interval(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Intervalo de confianza del 95 % para una proporción (Wilson): el "margen de error"."""
    if n == 0:
        return 0.0, 0.0
    p = hits / n
    denom = 1 + z ** 2 / n
    center = (p + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return round(float(center - half), 4), round(float(center + half), 4)


def precision_at_budget(scores: pd.Series, labels: pd.Series, budget: int) -> dict:
    top = scores.nlargest(budget).index
    tp = int(labels.loc[top].sum())
    return {"alertas": budget, "aciertos": tp, "precision": round(tp / budget, 4),
            "ic95_precision": wilson_interval(tp, budget),
            "recall": round(tp / max(1, labels.sum()), 4)}


def shap_importance(model, X: pd.DataFrame, n: int = 20000, seed: int = 0) -> pd.Series:
    try:
        import shap
    except ImportError:
        return pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    sample = X.sample(min(n, len(X)), random_state=seed)
    values = shap.TreeExplainer(model).shap_values(sample)
    if isinstance(values, list):
        values = values[1]
    return pd.Series(np.abs(values).mean(axis=0), index=X.columns).sort_values(ascending=False)
