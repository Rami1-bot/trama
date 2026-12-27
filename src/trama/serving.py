"""Servicio del modelo para la app: analizar una cuenta y simular la capacidad del equipo.

Usa los archivos que deja el notebook 02 en `trama_model/`:
  trama_model.txt · trama_model_solo_cuenta.txt · rank_reference.parquet ·
  example_cases.parquet · test_scores.parquet · metrics.json
"""

from __future__ import annotations

import json
import math
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

BINARY = {"no_history", "sends_and_receives", "hub_past", "merchant_past"}

# Descripción en lenguaje simple de cada variable (para la app)
FEATURE_INFO: dict[str, dict] = {
    "deg": {"label": "Contrapartes en la ventana", "group": "cuenta", "min": 0, "max": 200, "step": 1},
    "out_deg": {"label": "Cuentas a las que envió", "group": "cuenta", "min": 0, "max": 200, "step": 1},
    "in_deg": {"label": "Cuentas de las que recibió", "group": "cuenta", "min": 0, "max": 200, "step": 1},
    "n_tx_out": {"label": "Transferencias enviadas", "group": "cuenta", "min": 0, "max": 500, "step": 1},
    "n_tx_in": {"label": "Transferencias recibidas", "group": "cuenta", "min": 0, "max": 500, "step": 1},
    "new_cp": {"label": "Contrapartes NUEVAS (nunca antes vistas)", "group": "cuenta", "min": 0, "max": 100, "step": 1},
    "new_share": {"label": "Proporción de contrapartes nuevas", "group": "cuenta", "min": 0, "max": 1, "step": 0.01},
    "hist_deg": {"label": "Contrapartes en su historial", "group": "cuenta", "min": 0, "max": 500, "step": 1},
    "no_history": {"label": "Cuenta sin historial", "group": "cuenta", "binary": True},
    "max_daily_out_cp": {"label": "Máx. de destinos distintos en un día", "group": "cuenta", "min": 0, "max": 100, "step": 1},
    "max_daily_in_cp": {"label": "Máx. de orígenes distintos en un día", "group": "cuenta", "min": 0, "max": 100, "step": 1},
    "log_max_out_amt": {"label": "Mayor envío (log del monto)", "group": "cuenta", "min": 0, "max": 20, "step": 0.1, "log_amount": True},
    "log_max_in_amt": {"label": "Mayor ingreso (log del monto)", "group": "cuenta", "min": 0, "max": 20, "step": 0.1, "log_amount": True},
    "log_total_out": {"label": "Total enviado (log del monto)", "group": "cuenta", "min": 0, "max": 22, "step": 0.1, "log_amount": True},
    "log_total_in": {"label": "Total recibido (log del monto)", "group": "cuenta", "min": 0, "max": 22, "step": 0.1, "log_amount": True},
    "amt_vs_hist": {"label": "Monto frente a su historial", "group": "cuenta", "min": -10, "max": 10, "step": 0.1},
    "flow_ratio": {"label": "Equilibrio entre lo que entra y sale", "group": "cuenta", "min": 0, "max": 1, "step": 0.01},
    "sends_and_receives": {"label": "Envía y recibe", "group": "cuenta", "binary": True},
    "hub_past": {"label": "Era una cuenta 'hub' en el pasado", "group": "cuenta", "binary": True},
    "merchant_past": {"label": "Parecía un comercio en el pasado", "group": "cuenta", "binary": True},
    "nb_mean_new_cp": {"label": "Vecinos: contrapartes nuevas (promedio)", "group": "red", "min": 0, "max": 100, "step": 0.1},
    "nb_max_new_cp": {"label": "Vecinos: contrapartes nuevas (máximo)", "group": "red", "min": 0, "max": 200, "step": 1},
    "nb_share_new2": {"label": "Vecinos con 2 o más contrapartes nuevas", "group": "red", "min": 0, "max": 1, "step": 0.01},
    "nb_mean_deg": {"label": "Vecinos: contrapartes (promedio)", "group": "red", "min": 0, "max": 500, "step": 0.1},
    "nb_max_deg": {"label": "Vecinos: contrapartes (máximo)", "group": "red", "min": 0, "max": 5000, "step": 1},
    "nb_mean_log_max_amt": {"label": "Vecinos: mayor monto (log, promedio)", "group": "red", "min": 0, "max": 20, "step": 0.1, "log_amount": True},
    "nb_share_hub": {"label": "Vecinos que son 'hub'", "group": "red", "min": 0, "max": 1, "step": 0.01},
}

EXAMPLE_KINDS = {
    "alerta_correcta": "Alerta correcta: lavado que TRAMA pone entre sus alertas",
    "falsa_alarma": "Falsa alarma: cuenta normal que TRAMA alerta",
    "lavado_escapado": "Lavado que se le escapa a TRAMA",
    "normal": "Cuenta normal cualquiera",
}


class TramaService:
    def __init__(self, model_dir: str | Path):
        self.dir = Path(model_dir)
        if not (self.dir / "trama_model.txt").exists():
            raise FileNotFoundError(
                f"No encuentro el modelo en {self.dir}. Descarga el Output 'trama_model' del "
                "notebook 02 de Kaggle y descomprímelo ahí (o define TRAMA_MODEL_DIR).")
        import lightgbm as lgb

        self.meta = json.loads((self.dir / "metrics.json").read_text(encoding="utf-8"))
        self.features: list[str] = self.meta["features"]
        self.own: list[str] = self.meta["own_features"]
        self.budget: int = int(self.meta["presupuesto_alertas"])
        self.model = lgb.Booster(model_file=str(self.dir / "trama_model.txt"))
        own_path = self.dir / "trama_model_solo_cuenta.txt"
        self.model_own = lgb.Booster(model_file=str(own_path)) if own_path.exists() else None
        self.ref = pd.read_parquet(self.dir / "rank_reference.parquet")
        self.scores = pd.read_parquet(self.dir / "test_scores.parquet")
        self.examples = pd.read_parquet(self.dir / "example_cases.parquet")
        self.examples.index = self.examples.index.astype(str)

    # ------------------------------------------------------------------ utilidades
    def _pct(self, feature: str, value: float) -> float:
        """Percentil de un valor frente a la ventana de referencia (como `rank(pct=True)`)."""
        q = self.ref[feature].to_numpy()
        lo = np.searchsorted(q, value, side="left")
        hi = np.searchsorted(q, value, side="right")
        return float(((lo + hi) / 2) / len(q))

    def _row(self, values: dict) -> dict:
        missing = [f for f in self.features if f not in values]
        if missing:
            raise ValueError(f"Faltan variables: {', '.join(missing)}")
        return {f: float(values[f]) for f in self.features}

    @cached_property
    def thresholds(self) -> dict:
        """Puntaje mínimo para entrar en las `budget` alertas del examen."""
        out = {}
        for col in ("score_modelo", "score_solo_cuenta", "score_regla"):
            s = self.scores[col].to_numpy()
            out[col] = float(np.sort(s)[-self.budget]) if len(s) >= self.budget else float(s.min())
        return out

    def _rank_in_test(self, col: str, value: float) -> int:
        """Posición que ocuparía este puntaje entre todas las cuentas del examen (1 = la más riesgosa)."""
        return int((self.scores[col].to_numpy() > value).sum()) + 1

    # ------------------------------------------------------------------ analizar una cuenta
    def analyze(self, values: dict) -> dict:
        raw = self._row(values)
        ranked = {f: (raw[f] if f in BINARY else self._pct(f, raw[f])) for f in self.features}
        X = pd.DataFrame([ranked])[self.features]
        p_model = float(self.model.predict(X)[0])
        contrib = self.model.predict(X, pred_contrib=True)[0]
        bias = float(contrib[-1])
        shap = sorted(
            ({"feature": f, "label": FEATURE_INFO.get(f, {}).get("label", f),
              "group": FEATURE_INFO.get(f, {}).get("group", "cuenta"),
              "value": raw[f], "percentile": ranked[f] if f not in BINARY else None,
              "contribution": float(c)} for f, c in zip(self.features, contrib[:-1])),
            key=lambda d: abs(d["contribution"]), reverse=True)
        p_own = float(self.model_own.predict(X[self.own])[0]) if self.model_own else None
        rule = ranked["new_cp"]

        def block(col, value):
            pos = self._rank_in_test(col, value)
            return {"score": value, "posicion": pos, "total": int(len(self.scores)),
                    "top_pct": pos / len(self.scores), "alerta": value >= self.thresholds[col]}

        base_rate = float(self.scores["label"].mean())
        return {
            "presupuesto": self.budget,
            "modelo": block("score_modelo", p_model),
            "solo_cuenta": block("score_solo_cuenta", p_own) if p_own is not None else None,
            "regla": block("score_regla", rule),
            "tasa_base": base_rate,
            "shap": {"base_logodds": bias, "contribuciones": shap},
        }

    # ------------------------------------------------------------------ ejemplos
    def example_list(self, kind: str, n: int = 12, seed: int = 0) -> list[dict]:
        if kind not in EXAMPLE_KINDS:
            raise ValueError(f"Tipo desconocido: {kind}")
        ex = self.examples
        s = self.scores["score_modelo"].set_axis(self.scores.index.astype(str)).reindex(ex.index)
        alert = s >= self.thresholds["score_modelo"]
        lab = ex["label"] == 1
        mask = {"alerta_correcta": alert & lab, "falsa_alarma": alert & ~lab,
                "lavado_escapado": ~alert & lab, "normal": ~alert & ~lab}[kind]
        pick = ex[mask.fillna(False)]
        pick = pick.sample(min(n, len(pick)), random_state=seed) if len(pick) else pick
        return [{"id": i, "pattern": str(r.get("pattern", "")), "label": int(r["label"]),
                 "new_cp": float(r["new_cp"]), "deg": float(r["deg"])} for i, r in pick.iterrows()]

    def example(self, case_id: str) -> dict:
        if case_id not in self.examples.index:
            raise KeyError(case_id)
        r = self.examples.loc[case_id]
        return {"id": case_id, "label": int(r["label"]), "pattern": str(r.get("pattern", "")),
                "values": {f: float(r[f]) for f in self.features}}

    # ------------------------------------------------------------------ simulador de capacidad
    def simulate(self, budget: int, cost_per_review: float = 0.0, value_per_hit: float = 0.0) -> dict:
        y = self.scores["label"].to_numpy()
        total_pos = int(y.sum())
        n = len(y)
        budget = int(max(1, min(budget, n)))
        methods = {"modelo": "score_modelo", "solo_cuenta": "score_solo_cuenta", "regla": "score_regla"}
        out = {}
        for name, col in methods.items():
            order = np.argsort(-self.scores[col].to_numpy(), kind="stable")
            hits = int(y[order[:budget]].sum())
            out[name] = self._summary(hits, budget, total_pos, cost_per_review, value_per_hit)
        exp_hits = budget * total_pos / n
        out["azar"] = self._summary(exp_hits, budget, total_pos, cost_per_review, value_per_hit)
        return {"presupuesto": budget, "cuentas": n, "cuentas_con_lavado": total_pos, "metodos": out,
                "dataset": self.meta.get("dataset_examen", "")}

    @staticmethod
    def _summary(hits, budget, total_pos, cost, value) -> dict:
        p = hits / budget
        half = 1.96 * math.sqrt(max(p * (1 - p), 1e-12) / budget)
        return {"aciertos": hits, "falsas_alarmas": budget - hits, "precision": p,
                "precision_ic95": [max(0.0, p - half), min(1.0, p + half)],
                "recall": hits / max(total_pos, 1),
                "costo": budget * cost, "beneficio": hits * value,
                "neto": hits * value - budget * cost}

    def curve(self, points: int = 24) -> dict:
        n = len(self.scores)
        budgets = sorted({int(round(b)) for b in np.geomspace(50, min(n, 50000), points)})
        y = self.scores["label"].to_numpy()
        res = {"presupuestos": budgets}
        for name, col in {"modelo": "score_modelo", "solo_cuenta": "score_solo_cuenta",
                          "regla": "score_regla"}.items():
            cum = np.cumsum(y[np.argsort(-self.scores[col].to_numpy(), kind="stable")])
            res[name] = {"precision": [float(cum[b - 1] / b) for b in budgets],
                         "recall": [float(cum[b - 1] / max(y.sum(), 1)) for b in budgets]}
        res["azar"] = {"precision": [float(y.mean())] * len(budgets),
                       "recall": [b / n for b in budgets]}
        return res

    def info(self) -> dict:
        m = self.meta
        return {"dataset": m.get("dataset_examen"), "presupuesto": self.budget,
                "params": m.get("params"), "n_features": len(self.features),
                "n_own": len(self.own), "cuentas_prueba": m.get("cuentas_prueba"),
                "cuentas_con_lavado_prueba": m.get("cuentas_con_lavado_prueba"),
                "oficial": m.get("decision_en_validacion", {}).get("oficial"),
                "resultados": m.get("resultados"),
                "features": [{"name": f, **FEATURE_INFO.get(f, {"label": f, "group": "cuenta"})}
                             for f in self.features],
                "example_kinds": EXAMPLE_KINDS}
