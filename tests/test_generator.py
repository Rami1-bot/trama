from trama.cleaning import normalize_phone, normalize_text
from trama.generator import generate


def test_generator_plants_all_patterns(small_cfg):
    t = generate(small_cfg)
    patterns = set(t["labels"]["pattern"])
    assert {"normal", "family", "market", "guarantor", "institutional",
            "fraud_ring", "facade_ring"} <= patterns


def test_holdout_is_only_facade(small_cfg):
    labels = generate(small_cfg)["labels"]
    assert set(labels.loc[labels["holdout"], "pattern"]) == {"facade_ring"}


def test_generator_is_reproducible(small_cfg):
    a = generate(small_cfg)["applications"]
    b = generate(small_cfg)["applications"]
    assert a.equals(b)


def test_fraud_rings_share_devices(small_cfg):
    t = generate(small_cfg)
    df = t["applications"].merge(t["labels"], on="applicant_id")
    rings = df[df["pattern"] == "fraud_ring"].groupby("group_id")["device_id"].nunique()
    sizes = df[df["pattern"] == "fraud_ring"].groupby("group_id").size()
    assert (rings < sizes).all()


def test_normalization():
    assert normalize_phone("+51 987 654 321", 9) == "987654321"
    assert normalize_phone("(+51)987654321", 9) == "987654321"
    assert normalize_text("  AVENIDA  Pérez 123 ") == normalize_text("Av. Perez 123")
