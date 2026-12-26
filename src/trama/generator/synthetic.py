"""Generador de solicitudes de crédito sintéticas con red de vínculos.

Crea una población "normal" y le planta patrones:
  - Fraude:      anillos con dispositivo compartido, referencias en círculo y ráfaga.
  - Fraude oculto (holdout): domicilio fachada + GPS incoherente. No se usa para entrenar.
  - Inocentes difíciles: familias, mercados, avales comunes, teléfonos institucionales.

Salida (capa Bronze, con "ruido" de formato a propósito):
  applicants, applications, references, labels, markets_registry
"""

from __future__ import annotations

import string
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from faker import Faker


@dataclass
class _State:
    rng: np.random.Generator
    fake: Faker
    cfg: dict
    profile: dict
    applicants: list[dict] = field(default_factory=list)
    applications: list[dict] = field(default_factory=list)
    references: list[dict] = field(default_factory=list)
    labels: list[dict] = field(default_factory=list)
    markets: list[dict] = field(default_factory=list)
    used_phones: set = field(default_factory=set)
    group_counter: int = 0

    def next_group(self, prefix: str) -> str:
        self.group_counter += 1
        return f"{prefix}-{self.group_counter:04d}"


# --------------------------------------------------------------------------- utilidades

def _random_phone(st: _State) -> str:
    pattern = st.profile["phone"]["pattern"]
    while True:
        phone = "".join(str(st.rng.integers(0, 10)) if c == "#" else c for c in pattern)
        if phone not in st.used_phones:
            st.used_phones.add(phone)
            return phone


def _random_device(st: _State) -> str:
    chars = list(string.ascii_lowercase + string.digits)
    return "dev-" + "".join(st.rng.choice(chars, 12))


def _random_doc(st: _State) -> str:
    n = st.profile["id_document"]["digits"]
    return "".join(str(st.rng.integers(0, 10)) for _ in range(n))


def _random_address(st: _State) -> str:
    street_type = st.rng.choice(st.profile["street_types"])
    return f"{street_type} {st.fake.last_name()} {int(st.rng.integers(100, 2500))}"


def _district(st: _State, name: str | None = None) -> dict:
    districts = st.profile["districts"]
    if name:
        return next(d for d in districts if d["name"] == name)
    return districts[int(st.rng.integers(0, len(districts)))]


def _jitter(st: _State, lat: float, lon: float, km: float) -> tuple[float, float]:
    deg = km / 111.0
    return float(lat + st.rng.normal(0, deg)), float(lon + st.rng.normal(0, deg))


def _offset_far(st: _State, lat: float, lon: float, min_km: float = 15) -> tuple[float, float]:
    angle = st.rng.uniform(0, 2 * np.pi)
    dist = st.rng.uniform(min_km, min_km * 2) / 111.0
    return float(lat + dist * np.sin(angle)), float(lon + dist * np.cos(angle))


def _amount(st: _State, factor: float = 1.0) -> float:
    a = st.profile["amount"]
    return round(float(st.rng.lognormal(np.log(a["median"] * factor), a["sigma"])), 2)


# --------------------------------------------------------------------------- población base

def _new_person(st: _State, applied_at: pd.Timestamp, *, district: dict | None = None,
                phone_age: tuple[int, int] = (120, 3000), device_age: tuple[int, int] = (60, 1500),
                default_rate: float | None = None, amount_factor: float = 1.0) -> int:
    """Crea un solicitante con su solicitud. Devuelve el índice en las listas."""
    idx = len(st.applicants)
    d = district or _district(st)
    home_lat, home_lon = _jitter(st, d["lat"], d["lon"], km=1.5)
    gps_lat, gps_lon = _jitter(st, home_lat, home_lon, km=0.3)
    has_business = st.rng.random() < 0.5
    bd = _district(st) if has_business else None
    rate = st.cfg["generator"]["base_default_rate"] if default_rate is None else default_rate

    st.applicants.append({
        "applicant_id": f"A{idx + 1:06d}",
        "first_name": st.fake.first_name(),
        "last_name": st.fake.last_name(),
        "last_name2": st.fake.last_name(),
        "doc_id": _random_doc(st),
        "district": d["name"],
        "home_address": _random_address(st),
        "home_lat": home_lat,
        "home_lon": home_lon,
    })
    st.applications.append({
        "application_id": f"S{idx + 1:06d}",
        "applicant_id": f"A{idx + 1:06d}",
        "applied_at": applied_at,
        "amount": _amount(st, amount_factor),
        "term_months": int(st.rng.choice(st.profile["amount"]["term_months"])),
        "phone": _random_phone(st),
        "work_phone": _random_phone(st) if st.rng.random() < 0.3 else None,
        "device_id": _random_device(st),
        "phone_age_days": int(st.rng.integers(*phone_age)),
        "device_age_days": int(st.rng.integers(*device_age)),
        "gps_lat": gps_lat,
        "gps_lon": gps_lon,
        "business_address": _random_address(st) if has_business else None,
        "business_district": bd["name"] if bd else None,
        "defaulted_early": int(st.rng.random() < rate),
    })
    st.labels.append({
        "applicant_id": f"A{idx + 1:06d}",
        "is_fraud": 0,
        "pattern": "normal",
        "group_id": None,
        "holdout": False,
    })
    return idx


def _random_date(st: _State) -> pd.Timestamp:
    g = st.cfg["generator"]
    start = pd.Timestamp(g["start_date"])
    days = int(g["months"] * 30)
    return start + pd.Timedelta(days=int(st.rng.integers(0, days)),
                                minutes=int(st.rng.integers(0, 24 * 60)))


def _label(st: _State, idx: int, pattern: str, group: str, is_fraud: int = 0, holdout: bool = False):
    st.labels[idx].update(pattern=pattern, group_id=group, is_fraud=is_fraud, holdout=holdout)


def _ref(st: _State, src: int, dst: int, rel_type: str = "referencia"):
    if src != dst:
        st.references.append({
            "applicant_id": st.applicants[src]["applicant_id"],
            "related_applicant_id": st.applicants[dst]["applicant_id"],
            "rel_type": rel_type,
        })


# --------------------------------------------------------------------------- patrones inocentes

def _plant_families(st: _State, pool: list[int]):
    p = st.cfg["generator"]["patterns"]["families"]
    for _ in range(p["count"]):
        size = int(st.rng.integers(p["size"][0], p["size"][1] + 1))
        if len(pool) < size:
            break
        members = [pool.pop() for _ in range(size)]
        group = st.next_group("FAM")
        head = members[0]
        h_app, h_appl = st.applicants[head], st.applications[head]
        for m in members:
            a, s = st.applicants[m], st.applications[m]
            a["last_name"] = h_app["last_name"]
            a["district"] = h_app["district"]
            a["home_address"] = h_app["home_address"]
            a["home_lat"], a["home_lon"] = h_app["home_lat"], h_app["home_lon"]
            s["gps_lat"], s["gps_lon"] = _jitter(st, h_app["home_lat"], h_app["home_lon"], km=0.3)
            if m != head and st.rng.random() < p["share_phone_prob"]:
                s["phone"] = h_appl["phone"]
            if m != head and st.rng.random() < p["share_device_prob"]:
                s["device_id"] = h_appl["device_id"]
            _label(st, m, "family", group)
        for a_, b_ in zip(members, members[1:]):
            _ref(st, b_, a_)


def _plant_markets(st: _State, pool: list[int]):
    p = st.cfg["generator"]["patterns"]["markets"]
    for _ in range(p["count"]):
        size = int(st.rng.integers(p["size"][0], p["size"][1] + 1))
        if len(pool) < size:
            break
        d = _district(st)
        lat, lon = _jitter(st, d["lat"], d["lon"], km=1.0)
        market = {
            "market_name": f"Mercado {st.fake.last_name()}",
            "address": _random_address(st),
            "district": d["name"],
            "lat": lat,
            "lon": lon,
        }
        st.markets.append(market)
        group = st.next_group("MKT")
        for _ in range(size):
            m = pool.pop()
            s = st.applications[m]
            s["business_address"] = market["address"]
            s["business_district"] = market["district"]
            _label(st, m, "market", group)


def _plant_guarantors(st: _State, pool: list[int]):
    p = st.cfg["generator"]["patterns"]["shared_guarantors"]
    for _ in range(p["count"]):
        size = int(st.rng.integers(p["size"][0], p["size"][1] + 1))
        if len(pool) < size + 1:
            break
        guarantor = pool.pop()
        group = st.next_group("AVL")
        _label(st, guarantor, "guarantor", group)
        for _ in range(size):
            m = pool.pop()
            _ref(st, m, guarantor, rel_type="aval")
            _label(st, m, "guarantor", group)


def _plant_institutional_phones(st: _State, pool: list[int]):
    p = st.cfg["generator"]["patterns"]["institutional_phones"]
    for _ in range(p["count"]):
        size = int(st.rng.integers(p["size"][0], p["size"][1] + 1))
        if len(pool) < size:
            break
        number = _random_phone(st)
        group = st.next_group("INS")
        for _ in range(size):
            m = pool.pop()
            st.applications[m]["work_phone"] = number
            _label(st, m, "institutional", group)


# --------------------------------------------------------------------------- patrones de fraude

def _camouflage(st: _State, members: list[int], clean: list[int]):
    rate = st.cfg["generator"]["camouflage_rate"]
    for m in members:
        if clean and st.rng.random() < rate:
            _ref(st, m, clean[int(st.rng.integers(0, len(clean)))])


def _plant_fraud_rings(st: _State, clean: list[int]):
    p = st.cfg["generator"]["patterns"]["fraud_rings"]
    for _ in range(p["count"]):
        size = int(st.rng.integers(p["size"][0], p["size"][1] + 1))
        anchor = _random_date(st)
        d = _district(st)
        group = st.next_group("RNG")
        members = []
        for _ in range(size):
            when = anchor + pd.Timedelta(hours=int(st.rng.integers(0, p["window_days"] * 24)))
            m = _new_person(st, when, district=d, phone_age=(1, 45), device_age=(1, 30),
                            default_rate=0.9, amount_factor=1.6)
            members.append(m)
            _label(st, m, "fraud_ring", group, is_fraud=1)
        # 1 o 2 dispositivos compartidos por todo el anillo
        devices = [_random_device(st) for _ in range(1 if size <= 5 else 2)]
        phones = [_random_phone(st) for _ in range(max(1, size // 2))]
        addresses = [(_random_address(st), *_jitter(st, d["lat"], d["lon"], km=1.0)) for _ in range(2)]
        for i, m in enumerate(members):
            s, a = st.applications[m], st.applicants[m]
            s["device_id"] = devices[i % len(devices)]
            s["phone"] = phones[i % len(phones)]
            addr, lat, lon = addresses[i % len(addresses)]
            a["home_address"], a["home_lat"], a["home_lon"] = addr, lat, lon
            s["gps_lat"], s["gps_lon"] = _jitter(st, lat, lon, km=0.5)
        # referencias en círculo
        for i, m in enumerate(members):
            _ref(st, m, members[(i + 1) % size])
        _camouflage(st, members, clean)


def _plant_facade_rings(st: _State, clean: list[int]):
    """Tipología reservada: domicilio fachada + GPS lejos. Sin dispositivo compartido."""
    p = st.cfg["generator"]["patterns"]["facade_rings"]
    for _ in range(p["count"]):
        size = int(st.rng.integers(p["size"][0], p["size"][1] + 1))
        anchor = _random_date(st)
        d = _district(st)
        group = st.next_group("FCD")
        facade = _random_address(st)
        members = []
        for _ in range(size):
            when = anchor + pd.Timedelta(hours=int(st.rng.integers(0, p["window_days"] * 24)))
            m = _new_person(st, when, phone_age=(5, 60), device_age=(5, 60),
                            default_rate=0.9, amount_factor=1.4)
            s, a = st.applications[m], st.applicants[m]
            s["business_address"], s["business_district"] = facade, d["name"]
            s["gps_lat"], s["gps_lon"] = _offset_far(st, a["home_lat"], a["home_lon"])
            members.append(m)
            _label(st, m, "facade_ring", group, is_fraud=1, holdout=True)
        for m in members[1:]:
            _ref(st, m, members[0])
        _camouflage(st, members, clean)


# --------------------------------------------------------------------------- ruido de formato

def _noisy_phone(st: _State, phone: str | None) -> str | None:
    if not isinstance(phone, str) or st.rng.random() > st.cfg["generator"]["format_noise_rate"]:
        return phone
    prefix = st.profile["phone"]["prefix"]
    style = int(st.rng.integers(0, 3))
    if style == 0:
        return f"{prefix} {phone[:3]} {phone[3:6]} {phone[6:]}"
    if style == 1:
        return f"{phone[:3]}-{phone[3:6]}-{phone[6:]}"
    return f"({prefix}){phone}"


_EXPANSIONS = {"Av.": "Avenida", "Jr.": "Jirón", "Psje.": "Pasaje", "Calz.": "Calzada",
               "Priv.": "Privada", "St": "Street", "Ave": "Avenue", "Blvd": "Boulevard"}


def _noisy_text(st: _State, text: str | None) -> str | None:
    if not isinstance(text, str) or st.rng.random() > st.cfg["generator"]["format_noise_rate"]:
        return text
    style = int(st.rng.integers(0, 3))
    if style == 0:
        return text.upper()
    if style == 1:
        for short, long in _EXPANSIONS.items():
            if text.startswith(short + " "):
                return long + text[len(short):]
        return text
    return "  " + text.replace(" ", "  ") + " "


def _apply_noise(st: _State, applicants: pd.DataFrame, applications: pd.DataFrame):
    applications["phone"] = [_noisy_phone(st, p) for p in applications["phone"]]
    applications["work_phone"] = [_noisy_phone(st, p) for p in applications["work_phone"]]
    applicants["home_address"] = [_noisy_text(st, a) for a in applicants["home_address"]]
    applications["business_address"] = [_noisy_text(st, a) for a in applications["business_address"]]
    applicants["last_name"] = [_noisy_text(st, a) for a in applicants["last_name"]]


# --------------------------------------------------------------------------- API pública

def generate(cfg: dict) -> dict[str, pd.DataFrame]:
    """Genera todas las tablas de la capa Bronze a partir de la configuración."""
    rng = np.random.default_rng(cfg["seed"])
    profile = cfg["country_profile"]
    fake = Faker(profile["faker_locale"])
    Faker.seed(cfg["seed"])
    st = _State(rng=rng, fake=fake, cfg=cfg, profile=profile)

    n = cfg["generator"]["n_applicants"]
    for _ in range(n):
        _new_person(st, _random_date(st))

    # Referencias "normales": algunos solicitantes citan a otro solicitante al azar.
    for i in range(n):
        if rng.random() < 0.2:
            _ref(st, i, int(rng.integers(0, n)))

    pool = list(rng.permutation(n))
    _plant_families(st, pool)
    _plant_markets(st, pool)
    _plant_guarantors(st, pool)
    _plant_institutional_phones(st, pool)
    clean = list(pool)  # los que quedan sin patrón: clientes "limpios" para el camuflaje
    _plant_fraud_rings(st, clean)
    _plant_facade_rings(st, clean)

    applicants = pd.DataFrame(st.applicants)
    applications = pd.DataFrame(st.applications)
    _apply_noise(st, applicants, applications)

    return {
        "applicants": applicants,
        "applications": applications,
        "references": pd.DataFrame(st.references).drop_duplicates(),
        "labels": pd.DataFrame(st.labels),
        "markets_registry": pd.DataFrame(st.markets),
    }
