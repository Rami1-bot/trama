"""Bronze → Silver: normalización, resolución de entidades y seudonimización.

Esquema común de la capa Silver (cualquier fuente debe terminar aquí con este formato):
  applications  una fila por solicitud, sin datos personales en claro
  links         (application_id, attr_type, attr_key, district, applied_at): qué dato usa cada solicitud
  relations     (application_id, related_application_id, rel_type): referencias y avales
  labels        verdad conocida (solo para evaluar; el modelo no la ve como variable)
  markets       claves de direcciones de mercados (equivalente al directorio de INEI)
"""

from __future__ import annotations

import re
import unicodedata

import pandas as pd
from rapidfuzz import fuzz, process

from .privacy import get_salt, pseudonymize_series

_ABBREVIATIONS = {
    "avenida": "av", "jiron": "jr", "pasaje": "psje", "calzada": "calz", "privada": "priv",
    "street": "st", "avenue": "ave", "boulevard": "blvd", "calle": "calle", "manzana": "mz",
}


def strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def normalize_text(text) -> str | None:
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return None
    t = strip_accents(str(text)).lower()
    t = re.sub(r"[^\w\s]", " ", t)
    tokens = [_ABBREVIATIONS.get(tok, tok) for tok in t.split()]
    return " ".join(tokens) or None


def normalize_phone(phone, n_digits: int) -> str | None:
    if phone is None or (isinstance(phone, float) and pd.isna(phone)):
        return None
    digits = re.sub(r"\D", "", str(phone))
    return digits[-n_digits:] if len(digits) >= n_digits else None


def _split_numbers(address: str) -> tuple[str, str]:
    nums = " ".join(re.findall(r"\d+", address))
    words = re.sub(r"\d+", " ", address)
    return " ".join(words.split()), nums


def canonicalize_addresses(df: pd.DataFrame, col: str, district_col: str, threshold: int) -> pd.Series:
    """Une variantes de una misma dirección dentro de cada distrito.

    Solo se unen direcciones con el mismo número (para no juntar 'Av. Pérez 1203' con 'Av. Pérez 1208')
    y con texto parecido según RapidFuzz.
    """
    canonical = pd.Series(index=df.index, dtype=object)
    for district, block in df[[col, district_col]].dropna().groupby(district_col):
        reps: dict[str, list[str]] = {}  # número -> direcciones representativas
        for idx, addr in block[col].items():
            words, nums = _split_numbers(addr)
            candidates = reps.setdefault(nums, [])
            match = process.extractOne(words, candidates, scorer=fuzz.token_sort_ratio,
                                       score_cutoff=threshold) if candidates else None
            if match:
                rep_words = match[0]
            else:
                candidates.append(words)
                rep_words = words
            canonical[idx] = f"{district}|{rep_words}|{nums}"
    return canonical


def bronze_to_silver(bronze: dict[str, pd.DataFrame], cfg: dict) -> dict[str, pd.DataFrame]:
    salt = get_salt(cfg)
    n_digits = sum(1 for c in cfg["country_profile"]["phone"]["pattern"] if c != "+")
    threshold = cfg["pipeline"]["fuzzy_address_threshold"]

    appl = bronze["applicants"].copy()
    apps = bronze["applications"].copy()
    refs = bronze["references"].copy()
    labels = bronze["labels"].copy()
    markets = bronze["markets_registry"].copy()

    # --- normalización
    apps["phone_n"] = apps["phone"].map(lambda p: normalize_phone(p, n_digits))
    apps["work_phone_n"] = apps["work_phone"].map(lambda p: normalize_phone(p, n_digits))
    appl["home_address_n"] = appl["home_address"].map(normalize_text)
    apps["business_address_n"] = apps["business_address"].map(normalize_text)
    appl["last_name_n"] = appl["last_name"].map(normalize_text)
    markets["address_n"] = markets["address"].map(normalize_text)

    df = apps.merge(appl, on="applicant_id", how="left")

    # --- resolución de entidades (direcciones)
    df["home_addr_canon"] = canonicalize_addresses(df, "home_address_n", "district", threshold)
    df["biz_addr_canon"] = canonicalize_addresses(df, "business_address_n", "business_district",
                                                  threshold)
    markets["addr_canon"] = [f"{d}|{_split_numbers(a)[0]}|{_split_numbers(a)[1]}"
                             for d, a in zip(markets["district"], markets["address_n"])]

    # --- seudonimización (nada de datos personales en claro desde aquí)
    df["phone_key"] = pseudonymize_series(df["phone_n"], salt, "ph_")
    df["work_phone_key"] = pseudonymize_series(df["work_phone_n"], salt, "ph_")
    df["device_key"] = pseudonymize_series(df["device_id"], salt, "dv_")
    df["home_addr_key"] = pseudonymize_series(df["home_addr_canon"], salt, "ad_")
    df["biz_addr_key"] = pseudonymize_series(df["biz_addr_canon"], salt, "ad_")
    df["last_name_key"] = pseudonymize_series(df["last_name_n"], salt, "ln_")
    markets["addr_key"] = pseudonymize_series(markets["addr_canon"], salt, "ad_")

    applications = df[[
        "application_id", "applicant_id", "applied_at", "amount", "term_months", "district",
        "home_lat", "home_lon", "gps_lat", "gps_lon", "phone_age_days", "device_age_days",
        "last_name_key", "business_district", "defaulted_early",
    ]].copy()
    applications["applied_at"] = pd.to_datetime(applications["applied_at"])

    link_specs = [
        ("phone", "phone_key", "district"),
        ("work_phone", "work_phone_key", "district"),
        ("device", "device_key", "district"),
        ("home_address", "home_addr_key", "district"),
        ("business_address", "biz_addr_key", "business_district"),
    ]
    links = pd.concat([
        df[["application_id", key, dcol, "applied_at"]]
        .rename(columns={key: "attr_key", dcol: "district"})
        .assign(attr_type=attr)
        for attr, key, dcol in link_specs
    ], ignore_index=True).dropna(subset=["attr_key"])
    links["applied_at"] = pd.to_datetime(links["applied_at"])

    a2s = dict(zip(apps["applicant_id"], apps["application_id"]))
    relations = pd.DataFrame({
        "application_id": refs["applicant_id"].map(a2s),
        "related_application_id": refs["related_applicant_id"].map(a2s),
        "rel_type": refs["rel_type"],
    }).dropna()

    labels = labels.assign(application_id=labels["applicant_id"].map(a2s))[
        ["application_id", "is_fraud", "pattern", "group_id", "holdout"]]

    return {
        "applications": applications,
        "links": links[["application_id", "attr_type", "attr_key", "district", "applied_at"]],
        "relations": relations,
        "labels": labels,
        "markets": markets[["addr_key", "district"]],
    }


def validate_silver(silver: dict[str, pd.DataFrame]) -> list[str]:
    """Controles de calidad mínimos. Devuelve la lista de problemas (vacía si todo está bien)."""
    problems = []
    apps = silver["applications"]
    if apps["application_id"].duplicated().any():
        problems.append("application_id duplicado en applications")
    if apps["amount"].le(0).any():
        problems.append("montos no positivos")
    if silver["links"]["attr_key"].isna().any():
        problems.append("links con attr_key nulo")
    missing = set(silver["links"]["application_id"]) - set(apps["application_id"])
    if missing:
        problems.append(f"{len(missing)} links apuntan a solicitudes inexistentes")
    pii_cols = {"phone", "device_id", "doc_id", "first_name", "home_address"}
    for name, table in silver.items():
        leaked = pii_cols & set(table.columns)
        if leaked:
            problems.append(f"{name} contiene datos personales en claro: {sorted(leaked)}")
    return problems
