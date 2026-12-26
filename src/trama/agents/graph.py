"""FASE 4 · Protocolo de investigación con LangGraph.

    caso → Acusador → Defensor → Verificador ─┬─(hechos rechazados y quedan intentos)→ Acusador
                                              └─→ Revisión humana (pausa) → decisión

- El flujo (quién actúa y cuándo) es determinista y auditable.
- El LLM solo redacta los argumentos.
- La revisión humana es obligatoria: el grafo se detiene con `interrupt` hasta que el especialista decide.

Modo sin API (TRAMA_LLM=mock): los agentes arman argumentos a partir de las señales del caso,
para poder probar el flujo completo sin costo.

Instalar:  pip install -e ".[agents]"
"""

from __future__ import annotations

import os
from typing import TypedDict

from .schemas import Argument, Fact, Verification
from .tools import get_case, shared_attributes, verify_fact_ids

MAX_RETRIES = 2


class InvestigationState(TypedDict, total=False):
    case_id: str
    accusation: dict
    defense: dict
    verification: dict
    retries: int
    decision: str


# --------------------------------------------------------------------------- LLM

def _llm_argument(role: str, case_id: str) -> Argument:
    """Redacta el argumento de un rol. TODO (Fase 4): reemplazar el modo mock por la API de Claude
    con salida estructurada (Argument) y las herramientas de tools.py."""
    if os.environ.get("TRAMA_LLM", "mock") != "mock":
        raise NotImplementedError("Conectar aquí la API de Claude (ver docs/roadmap.md, Fase 4).")

    case = get_case(case_id)
    attrs = shared_attributes(case_id)
    if role == "acusador":
        facts = [Fact(statement=f"{a['type']} compartido por {a['shared_by']} solicitudes",
                      evidence_ids=[a["id"]])
                 for a in attrs if not a["is_hub"] and not a["is_market"]][:3]
        summary = "Posible red coordinada: " + "; ".join(case["top_signals"]).lower()
    else:
        leg = case["legitimacy"]
        reasons = [k for k in ("family", "market", "guarantor") if leg[k]]
        facts = [Fact(statement=f"{a['type']} institucional o de mercado", evidence_ids=[a["id"]])
                 for a in attrs if a["is_hub"] or a["is_market"]][:3]
        summary = ("Explicación legítima posible: " + ", ".join(reasons)) if reasons else \
            "No se encontró una explicación legítima clara."
    return Argument(role=role, summary=summary, facts=facts)


# --------------------------------------------------------------------------- nodos

def accuser(state: InvestigationState) -> InvestigationState:
    return {"accusation": _llm_argument("acusador", state["case_id"]).model_dump()}


def defender(state: InvestigationState) -> InvestigationState:
    return {"defense": _llm_argument("defensor", state["case_id"]).model_dump()}


def verifier(state: InvestigationState) -> InvestigationState:
    verified, rejected = [], []
    for arg in (state["accusation"], state["defense"]):
        for fact in arg["facts"]:
            ok = verify_fact_ids(state["case_id"], fact["evidence_ids"])
            (verified if ok else rejected).append(Fact(**fact))
    v = Verification(verified=verified, rejected=rejected)
    return {"verification": v.model_dump(), "retries": state.get("retries", 0) + 1}


def route_after_verification(state: InvestigationState) -> str:
    if state["verification"]["rejected"] and state.get("retries", 0) <= MAX_RETRIES:
        return "accuser"
    return "human_review"


def human_review(state: InvestigationState) -> InvestigationState:
    from langgraph.types import interrupt

    decision = interrupt({"case_id": state["case_id"], "verification": state["verification"],
                          "question": "¿aprobar, descartar o escalar?"})
    return {"decision": decision}


def build_investigation_graph(checkpointer=None):
    from langgraph.graph import END, START, StateGraph

    g = StateGraph(InvestigationState)
    g.add_node("accuser", accuser)
    g.add_node("defender", defender)
    g.add_node("verifier", verifier)
    g.add_node("human_review", human_review)
    g.add_edge(START, "accuser")
    g.add_edge("accuser", "defender")
    g.add_edge("defender", "verifier")
    g.add_conditional_edges("verifier", route_after_verification,
                            {"accuser": "accuser", "human_review": "human_review"})
    g.add_edge("human_review", END)
    if checkpointer is None:
        from langgraph.checkpoint.memory import MemorySaver
        checkpointer = MemorySaver()
    return g.compile(checkpointer=checkpointer)
