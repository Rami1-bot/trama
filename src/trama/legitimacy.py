"""Filtro de legitimidad: buscar primero la explicación inocente.

Regla de oro: las variables sensibles (apellido, zona, tipo de negocio) solo pueden BAJAR una alerta,
nunca subirla. Por eso se usan aquí, y no como variables del modelo de riesgo.

Patrones legítimos que reconoce:
  - Familia:        mismo apellido + mismo domicilio, grupo pequeño.
  - Mercado:        dirección de negocio que figura en el directorio de mercados.
  - Aval común:     una persona que avala a pocas personas.
  - Institucional:  dato compartido por muchas solicitudes de varias zonas (ya viene marcado como hub).
"""

from __future__ import annotations

import pandas as pd


def legitimacy_for_case(members: pd.DataFrame, internal_links: pd.DataFrame,
                        internal_rel: pd.DataFrame, cfg: dict) -> dict:
    """members: solicitudes del caso (con last_name_key y application_id).
    internal_links: vínculos compartidos entre miembros del caso (con home_address keys).
    internal_rel: referencias y avales entre miembros del caso.
    """
    p = cfg["pipeline"]
    n = len(members)
    explained: set[str] = set()

    # --- familia: mismo apellido y mismo domicilio
    home = internal_links[internal_links["attr_type"] == "home_address"][["application_id", "attr_key"]]
    fam = members[["application_id", "last_name_key"]].merge(home, on="application_id")
    family_size = 0
    if not fam.empty:
        grp = fam.groupby(["last_name_key", "attr_key"])["application_id"].apply(set)
        biggest = max(grp, key=len)
        if 2 <= len(biggest) <= p["family_max_size"]:
            family_size = len(biggest)
            explained |= biggest

    # --- mercado
    mkt = internal_links[internal_links["is_market"]]
    market_members = set(mkt["application_id"])
    explained |= market_members

    # --- aval común (una persona avala a pocas personas)
    avals = internal_rel[internal_rel["rel_type"] == "aval"]
    guarantor_members: set[str] = set()
    if not avals.empty:
        for guarantor, grp in avals.groupby("related_application_id"):
            if len(grp) <= 3:
                guarantor_members |= set(grp["application_id"]) | {guarantor}
    explained |= guarantor_members

    # --- institucional: miembros unidos solo por datos marcados como hub
    hub_members = set(internal_links[internal_links["is_hub"]]["application_id"])
    non_hub_members = set(internal_links[~internal_links["is_hub"]]["application_id"])
    institutional_only = hub_members - non_hub_members
    explained |= institutional_only

    return {
        "family_flag": int(family_size >= 2),
        "family_size": family_size,
        "market_flag": int(bool(market_members)),
        "guarantor_flag": int(bool(guarantor_members)),
        "institutional_share": len(institutional_only) / n if n else 0.0,
        "legit_share": len(explained & set(members["application_id"])) / n if n else 0.0,
    }
