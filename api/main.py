"""FASE 5 · API de TRAMA (FastAPI). Lee la capa Gold y la sirve a la web.

Correr:  uvicorn api.main:app --reload
Instalar: pip install -e ".[api]"
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from trama.config import load_config

cfg = load_config()
GOLD = Path(cfg["paths"]["gold"])

app = FastAPI(title="TRAMA API", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:3000"], allow_methods=["*"],
                   allow_headers=["*"])

DECISIONS: dict[str, str] = {}  # TODO (Fase 5): guardar en Supabase/Postgres o SQLite


def _load(name: str):
    path = GOLD / name
    if not path.exists():
        raise HTTPException(503, f"Falta {name}. Corre primero: make data")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@app.get("/health")
def health():
    return {"status": "ok"}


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


# TODO (Fase 5): POST /cases/{id}/investigate → ejecuta el grafo de agentes con streaming (SSE)
# TODO (Fase 5): POST /analyze → recibe una solicitud nueva y devuelve su red y su índice
