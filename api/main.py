"""FASE 5 · API de TRAMA (FastAPI).

Dos partes:
  · App interactiva (modelo entrenado en Kaggle): /model/info, /analyze, /examples, /simulate, /curve
  · Casos de la Fase 1 (datos sintéticos, capa Gold): /metrics, /cases

Correr:   uvicorn api.main:app --reload       →  http://localhost:8000/docs
Instalar: pip install -e ".[api,model]"
Modelo:   descomprime el Output 'trama_model' del notebook 02 en models/trama_model/
          (o define la variable TRAMA_MODEL_DIR)
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from trama.config import load_config
from trama.serving import TramaService

ROOT = Path(__file__).resolve().parents[1]
cfg = load_config()
GOLD = Path(cfg["paths"]["gold"])
MODEL_DIR = Path(os.environ.get("TRAMA_MODEL_DIR", ROOT / "models" / "trama_model"))
ORIGINS = os.environ.get("TRAMA_WEB_ORIGINS", "http://localhost:3000").split(",")

app = FastAPI(title="TRAMA API", version="0.2.0",
              description="Analiza cuentas con el modelo de TRAMA y simula la capacidad del equipo.")
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=["*"], allow_headers=["*"])

DECISIONS: dict[str, str] = {}  # TODO: guardar en SQLite o Postgres


@lru_cache(maxsize=1)
def service() -> TramaService:
    try:
        return TramaService(MODEL_DIR)
    except FileNotFoundError as e:
        raise HTTPException(503, str(e)) from e


@app.get("/health")
def health():
    return {"status": "ok", "modelo": (MODEL_DIR / "trama_model.txt").exists()}


# --------------------------------------------------------------------------- app interactiva

@app.get("/model/info")
def model_info():
    return service().info()


class AnalyzeRequest(BaseModel):
    values: dict[str, float] = Field(..., description="Valor crudo de cada variable del modelo")


@app.post("/analyze")
def analyze(body: AnalyzeRequest):
    try:
        return service().analyze(body.values)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.get("/examples")
def examples(kind: str = "alerta_correcta", n: int = Query(12, ge=1, le=50), seed: int = 0):
    try:
        return service().example_list(kind, n, seed)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.get("/examples/{case_id}")
def example(case_id: str):
    try:
        return service().example(case_id)
    except KeyError as e:
        raise HTTPException(404, "Caso no encontrado") from e


@app.get("/simulate")
def simulate(budget: int = Query(2000, ge=1), cost_per_review: float = Query(0, ge=0),
             value_per_hit: float = Query(0, ge=0)):
    return service().simulate(budget, cost_per_review, value_per_hit)


@app.get("/curve")
def curve():
    return service().curve()


# --------------------------------------------------------------------------- Fase 1 (casos sintéticos)

def _load(name: str):
    path = GOLD / name
    if not path.exists():
        raise HTTPException(503, f"Falta {name}. Corre primero: make data")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@app.get("/metrics")
def metrics():
    return _load("metrics.json")


@app.get("/cases")
def list_cases(limit: int = 40):
    cases = _load("web/cases.json")[:limit]
    return [{k: v for k, v in c.items() if k != "graph"} | {"status": DECISIONS.get(c["case_id"],
                                                                                    c["status"])}
            for c in cases]


@app.get("/cases/{case_id}")
def get_case(case_id: str):
    for c in _load("web/cases.json"):
        if c["case_id"] == case_id:
            return c | {"status": DECISIONS.get(case_id, c["status"])}
    raise HTTPException(404, "Caso no encontrado")


class Decision(BaseModel):
    decision: str  # aprobado | descartado | escalado


@app.post("/cases/{case_id}/decision")
def decide(case_id: str, body: Decision):
    if body.decision not in {"aprobado", "descartado", "escalado"}:
        raise HTTPException(422, "Decisión no válida")
    DECISIONS[case_id] = body.decision
    return {"case_id": case_id, "status": body.decision}
