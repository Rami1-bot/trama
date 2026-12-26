"""FASE 4 · Formato fijo de las salidas de los agentes (Pydantic)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Fact(BaseModel):
    """Un hecho citado por un agente. Debe poder comprobarse en el grafo."""
    statement: str = Field(description="Hecho en lenguaje simple")
    evidence_ids: list[str] = Field(description="IDs de nodos o aristas del grafo que lo sustentan")


class Argument(BaseModel):
    role: Literal["acusador", "defensor"]
    summary: str
    facts: list[Fact]


class Verification(BaseModel):
    verified: list[Fact]
    rejected: list[Fact]
    notes: str = ""


class CaseFile(BaseModel):
    """Ficha del caso que ve el especialista."""
    case_id: str
    risk_index: float
    risk_note: str = "Índice de prioridad para revisión, no probabilidad de fraude."
    top_signals: list[str]
    accusation: Argument
    defense: Argument
    verification: Verification
    recommended_action: Literal["aprobar", "solicitar_documentos", "visita_de_campo", "escalar"]
    decision: Literal["pendiente", "aprobado", "descartado", "escalado"] = "pendiente"
